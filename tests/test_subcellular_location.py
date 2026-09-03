from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from subcellular_location import (  # noqa: E402
    SCHEMA_VERSION,
    LocationAwareEmbedding,
    NoMatchingLocationAnnotationsError,
    attach_location_embedding,
    build_location_index,
    checkpoint_contains_component,
    configure_model_location_embeddings,
    ensure_location_artifacts_absent,
    load_location_annotations,
    load_component_state_dict,
    resolve_location_annotation_file,
    save_location_artifacts,
)


class TinyEmbeddingModel(nn.Module):
    def __init__(self, num_embeddings: int = 3, embedding_dim: int = 4) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)


class TinyGeneModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = TinyEmbeddingModel()


class TinyProteinModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.adt_model = nn.Module()
        self.adt_model.token_emb = nn.Embedding(3, 4)


class BufferedLinear(nn.Linear):
    def __init__(self) -> None:
        super().__init__(3, 2)
        self.register_buffer("fusion_scale", torch.tensor(1.0))


class MultiEmbeddingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = TinyEmbeddingModel()
        self.second = TinyEmbeddingModel()


class EmbeddingWithAuxiliaryLayers(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(3, 4)
        self.auxiliary = nn.ModuleList([nn.Linear(4, 4) for _ in range(5)])


class SubcellularLocationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def write(self, name: str, content: str) -> Path:
        path = self.root / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_parses_tsv_csv_and_json_with_normalization(self) -> None:
        tsv = self.write(
            "locations.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            " RNA \t LMNA \t Subcellular Location:  Nuclear   Lamina. \n"
            "gene\tLMNA\tnuclear lamina\n"
            "ADT\tCD74\t Plasma Membrane | Endoplasmic Reticulum \n",
        )
        csv_path = self.write(
            "locations.csv",
            "feature_type,feature_id,subcellular_location\n"
            'protein,CD74,"Plasma Membrane; endoplasmic reticulum"\n',
        )
        json_path = self.write(
            "locations.json",
            json.dumps(
                {
                    "gene": {"LMNA": ["NUCLEAR  LAMINA."]},
                    "protein": {"CD74": ["plasma membrane"]},
                }
            ),
        )
        plain_json_path = self.write(
            "plain.json", json.dumps({"LMNA": ["nucleus"]})
        )

        tsv_annotations = load_location_annotations(tsv)
        csv_annotations = load_location_annotations(csv_path)
        json_annotations = load_location_annotations(json_path)
        plain_annotations = load_location_annotations(plain_json_path)

        self.assertEqual(
            tsv_annotations.locations["gene"]["LMNA"], ("nuclear lamina",)
        )
        self.assertEqual(
            tsv_annotations.locations["protein"]["CD74"],
            ("endoplasmic reticulum", "plasma membrane"),
        )
        self.assertEqual(
            csv_annotations.locations["protein"]["CD74"],
            ("endoplasmic reticulum", "plasma membrane"),
        )
        self.assertEqual(
            json_annotations.locations["gene"]["LMNA"], ("nuclear lamina",)
        )
        self.assertTrue(plain_annotations.supports("gene"))
        self.assertTrue(plain_annotations.supports("protein"))

    def test_common_missing_location_labels_are_ignored(self) -> None:
        annotation_path = self.write(
            "missing_labels.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tMissingNan\tnan\n"
            "protein\tMissingDetected\tnot detected\n"
            "protein\tMissingAvailable\tnot available\n"
            "protein\tMissingUnannotated\tunannotated\n"
            "protein\tAlpha\tnucleus\n",
        )

        annotations = load_location_annotations(annotation_path)

        self.assertEqual(annotations.locations["protein"], {"Alpha": ("nucleus",)})

    def test_location_vocabulary_and_alignment_are_row_order_independent(self) -> None:
        header = "feature_type\tfeature_id\tsubcellular_location\n"
        rows = [
            "protein\tAlpha\tnucleus\n",
            "protein\tAlpha\tcytoplasm\n",
            "protein\tBeta\tplasma membrane\n",
        ]
        first = self.write("first.tsv", header + "".join(rows))
        second = self.write("second.tsv", header + "".join(reversed(rows)))
        # Mapping insertion order intentionally differs from integer token order.
        vocabulary = {"cls": 2, "Beta": 0, "Alpha": 1}

        first_index = build_location_index(vocabulary, first, "protein")
        second_index = build_location_index(vocabulary, second, "protein")

        self.assertEqual(first_index.location_vocabulary, second_index.location_vocabulary)
        self.assertTrue(
            torch.equal(first_index.token_location_ids, second_index.token_location_ids)
        )
        plasma_membrane_id = first_index.location_vocabulary.index("plasma membrane")
        self.assertEqual(first_index.token_location_ids[0, 0].item(), plasma_membrane_id)
        self.assertEqual(first_index.token_location_ids[2].count_nonzero().item(), 0)

    def test_matching_tolerates_token_whitespace_without_hash_collision(self) -> None:
        annotation_path = self.write(
            "whitespace_token.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tCD278\tplasma membrane\n",
        )

        whitespace_index = build_location_index(
            {"CD278 ": 0, "cls": 1}, annotation_path, "protein"
        )
        stripped_index = build_location_index(
            {"CD278": 0, "cls": 1}, annotation_path, "protein"
        )

        self.assertEqual(
            whitespace_index.token_location_ids[0].count_nonzero().item(), 1
        )
        self.assertTrue(
            torch.equal(
                whitespace_index.token_location_ids,
                stripped_index.token_location_ids,
            )
        )
        self.assertNotEqual(
            whitespace_index.token_vocabulary_sha256,
            stripped_index.token_vocabulary_sha256,
        )

    def test_ambiguous_normalized_token_match_is_not_guessed(self) -> None:
        annotation_path = self.write(
            "ambiguous_token.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tCd278\tplasma membrane\n"
            "protein\tAlpha\tnucleus\n",
        )
        location_index = build_location_index(
            {"CD278": 0, "cd278 ": 1, "Alpha": 2},
            annotation_path,
            "protein",
        )

        self.assertEqual(location_index.unmatched_annotation_count, 1)
        self.assertEqual(location_index.token_location_ids[0].count_nonzero().item(), 0)
        self.assertEqual(location_index.token_location_ids[1].count_nonzero().item(), 0)
        self.assertEqual(location_index.token_location_ids[2].count_nonzero().item(), 1)

    def test_special_tokens_never_receive_location_annotations(self) -> None:
        annotation_path = self.write(
            "special_tokens.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\t CLS \tnucleus\n"
            "protein\t <CLS> \tnucleus\n"
            "protein\t<PAD>\tnucleus\n"
            "protein\t<eOc>\tnucleus\n"
            "protein\tAlpha\tnucleus\n",
        )
        location_index = build_location_index(
            {" cls ": 0, "<CLS>": 1, "<pad>": 2, "<EOC>": 3, "Alpha": 4},
            annotation_path,
            "protein",
        )

        self.assertEqual(location_index.ignored_special_annotation_count, 4)
        self.assertEqual(location_index.unmatched_annotation_count, 0)
        self.assertEqual(location_index.token_location_ids[:4].count_nonzero().item(), 0)
        self.assertEqual(location_index.token_location_ids[4].count_nonzero().item(), 1)
        self.assertEqual(location_index.manifest()["ignored_special_annotation_count"], 4)

    def test_all_annotation_can_match_only_one_requested_modality(self) -> None:
        annotation_path = self.write(
            "all_gene_only.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "all\tGeneOnly\tnucleus\n",
        )
        gene_model = TinyGeneModel()
        protein_model = TinyProteinModel()

        _, indices = configure_model_location_embeddings(
            annotation_path,
            gene_model=gene_model,
            gene_vocabulary={"GeneOnly": 0, "OtherGene": 1, "<pad>": 2},
            protein_model=protein_model,
            protein_vocabulary={"ProteinOnly": 0, "OtherProtein": 1, "cls": 2},
        )

        self.assertEqual([index.feature_type for index in indices], ["gene"])
        self.assertIsInstance(gene_model.encoder.embedding, LocationAwareEmbedding)
        self.assertIsInstance(protein_model.adt_model.token_emb, nn.Embedding)
        self.assertNotIsInstance(
            protein_model.adt_model.token_emb, LocationAwareEmbedding
        )

    def test_explicit_modality_with_no_token_matches_is_rejected(self) -> None:
        annotation_path = self.write(
            "explicit_mismatch.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "gene\tGeneOnly\tnucleus\n"
            "protein\tWrongProtein\tplasma membrane\n",
        )

        with self.assertRaisesRegex(
            NoMatchingLocationAnnotationsError, "none of the protein annotations"
        ):
            configure_model_location_embeddings(
                annotation_path,
                gene_model=TinyGeneModel(),
                gene_vocabulary={"GeneOnly": 0, "OtherGene": 1, "<pad>": 2},
                protein_model=TinyProteinModel(),
                protein_vocabulary={
                    "ProteinOnly": 0,
                    "OtherProtein": 1,
                    "cls": 2,
                },
            )

    def test_token_alignment_and_multilocation_mean_additive_fusion(self) -> None:
        annotation_path = self.write(
            "protein.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\talpha\tnucleus\n"
            "protein\talpha\tcytoplasm\n"
            "protein\tBeta\tplasma membrane\n",
        )
        vocabulary = {"Beta": 0, "Alpha": 1, "cls": 2}
        location_index = build_location_index(vocabulary, annotation_path, "protein")
        base = nn.Embedding(3, 2)
        with torch.no_grad():
            base.weight.copy_(torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]))
        embedding = LocationAwareEmbedding(
            base,
            location_index.token_location_ids,
            len(location_index.location_vocabulary),
            token_vocabulary_sha256=location_index.token_vocabulary_sha256,
        )
        with torch.no_grad():
            embedding.location_embedding.weight.zero_()
            embedding.location_embedding.weight[
                location_index.location_vocabulary.index("cytoplasm")
            ] = torch.tensor([2.0, 0.0])
            embedding.location_embedding.weight[
                location_index.location_vocabulary.index("nucleus")
            ] = torch.tensor([0.0, 4.0])
            embedding.location_embedding.weight[
                location_index.location_vocabulary.index("plasma membrane")
            ] = torch.tensor([6.0, 8.0])

        actual = embedding(torch.tensor([[0, 1, 2]]))
        expected = torch.tensor([[[7.0, 9.0], [3.0, 4.0], [3.0, 3.0]]])
        torch.testing.assert_close(actual, expected)

    def test_missing_annotation_leaves_embedding_unchanged(self) -> None:
        annotation_path = self.write(
            "missing.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n",
        )
        vocabulary = {"Alpha": 0, "Missing": 1, "cls": 2}
        model = TinyEmbeddingModel()
        original_weight = model.embedding.weight.detach().clone()
        attach_location_embedding(
            model, "embedding", vocabulary, annotation_path, "protein"
        )
        with torch.no_grad():
            model.embedding.location_embedding.weight[1:].fill_(7.0)

        output = model.embedding(torch.tensor([1, 2]))
        torch.testing.assert_close(output, original_weight[torch.tensor([1, 2])])

    def test_zero_initialized_location_weights_receive_gradients(self) -> None:
        annotation_path = self.write(
            "gradient.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n",
        )
        model = TinyEmbeddingModel()
        index = attach_location_embedding(
            model,
            "embedding",
            {"Alpha": 0, "Missing": 1, "cls": 2},
            annotation_path,
            "protein",
        )
        self.assertEqual(model.embedding.location_embedding.weight.count_nonzero().item(), 0)

        model.embedding(torch.tensor([0])).sum().backward()
        location_id = index.location_vocabulary.index("nucleus")
        gradient = model.embedding.location_embedding.weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(gradient[location_id].abs().sum().item(), 0.0)
        self.assertEqual(gradient[0].abs().sum().item(), 0.0)

    def test_legacy_state_dict_loads_strictly_and_starts_with_zero_locations(self) -> None:
        annotation_path = self.write(
            "legacy.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n",
        )
        model = TinyEmbeddingModel()
        legacy_state = copy.deepcopy(model.state_dict())
        attach_location_embedding(
            model,
            "embedding",
            {"Alpha": 0, "Missing": 1, "cls": 2},
            annotation_path,
            "protein",
        )

        with self.assertWarnsRegex(UserWarning, "legacy checkpoint"):
            incompatible = model.load_state_dict(legacy_state, strict=True)

        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])
        torch.testing.assert_close(model.embedding.weight, legacy_state["embedding.weight"])
        self.assertEqual(model.embedding.location_embedding.weight.count_nonzero().item(), 0)

    def test_component_loader_accepts_all_historical_prefix_layouts(self) -> None:
        reference = nn.Linear(3, 2)
        with torch.no_grad():
            reference.weight.copy_(torch.arange(6, dtype=torch.float32).reshape(2, 3))
            reference.bias.copy_(torch.tensor([7.0, 8.0]))
        layouts = {
            "direct": "",
            "module.": "module.",
            "rna_model.": "rna_model.",
            "module.rna_model.": "module.rna_model.",
        }

        for expected_layout, prefix in layouts.items():
            with self.subTest(layout=expected_layout):
                target = nn.Linear(3, 2)
                checkpoint = {
                    prefix + key: value.detach().clone()
                    for key, value in reference.state_dict().items()
                }
                report = load_component_state_dict(target, checkpoint, "rna_model")
                self.assertEqual(report["prefix"], expected_layout)
                self.assertEqual(report["matched_keys"], ("bias", "weight"))
                torch.testing.assert_close(target.weight, reference.weight)
                torch.testing.assert_close(target.bias, reference.bias)

    def test_component_loader_rejects_conflicting_tied_prefix_layouts(self) -> None:
        direct = nn.Linear(3, 2)
        component = nn.Linear(3, 2)
        with torch.no_grad():
            direct.weight.fill_(1.0)
            direct.bias.fill_(2.0)
            component.weight.fill_(3.0)
            component.bias.fill_(4.0)
        checkpoint = {
            **{
                key: value.detach().clone()
                for key, value in direct.state_dict().items()
            },
            **{
                "rna_model." + key: value.detach().clone()
                for key, value in component.state_dict().items()
            },
        }

        with self.assertRaisesRegex(RuntimeError, "Ambiguous checkpoint prefix"):
            load_component_state_dict(nn.Linear(3, 2), checkpoint, "rna_model")

    def test_component_loader_accepts_identical_tied_prefix_layouts(self) -> None:
        reference = nn.Linear(3, 2)
        checkpoint = {
            **{
                key: value.detach().clone()
                for key, value in reference.state_dict().items()
            },
            **{
                "rna_model." + key: value.detach().clone()
                for key, value in reference.state_dict().items()
            },
        }
        target = nn.Linear(3, 2)

        report = load_component_state_dict(target, checkpoint, "rna_model")

        self.assertEqual(report["prefix"], "direct")
        torch.testing.assert_close(target.weight, reference.weight)
        torch.testing.assert_close(target.bias, reference.bias)

    def test_component_loader_requires_explicit_partial_transfer(self) -> None:
        target = nn.Linear(3, 2)
        original_weight = target.weight.detach().clone()
        compatible_bias = torch.tensor([11.0, 12.0])
        checkpoint = {
            "module.rna_model.weight": torch.zeros(9, 9),
            "module.rna_model.bias": compatible_bias,
        }
        with self.assertRaisesRegex(RuntimeError, "allow_partial=True"):
            load_component_state_dict(target, checkpoint, "rna_model")

        report = load_component_state_dict(
            target,
            checkpoint,
            "rna_model",
            allow_partial=True,
        )
        self.assertEqual(report["matched_keys"], ("bias",))
        self.assertIn("weight", report["missing_keys"])
        torch.testing.assert_close(target.weight, original_weight)
        torch.testing.assert_close(target.bias, compatible_bias)

        with self.assertRaisesRegex(RuntimeError, "no compatible tensors"):
            load_component_state_dict(
                nn.Linear(3, 2),
                {"module.rna_model.weight": torch.zeros(9, 9)},
                "rna_model",
            )

    def test_component_loader_does_not_misclassify_ordinary_named_buffer(self) -> None:
        target = BufferedLinear()
        checkpoint_missing_scale = {
            "weight": target.weight.detach().clone(),
            "bias": target.bias.detach().clone(),
        }

        with self.assertRaisesRegex(RuntimeError, "fusion_scale"):
            load_component_state_dict(target, checkpoint_missing_scale, "rna_model")

        plain_target = nn.Linear(3, 2)
        checkpoint_with_extra_scale = {
            **{
                key: value.detach().clone()
                for key, value in plain_target.state_dict().items()
            },
            "fusion_scale": torch.tensor(2.0),
        }
        report = load_component_state_dict(
            plain_target, checkpoint_with_extra_scale, "rna_model"
        )
        self.assertFalse(report["legacy_location_checkpoint"])

    def test_component_loader_reports_legacy_location_weight(self) -> None:
        annotation_path = self.write(
            "component_legacy.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n",
        )
        legacy_model = TinyEmbeddingModel()
        legacy_state = {
            "module.adt_model." + key: value.detach().clone()
            for key, value in legacy_model.state_dict().items()
        }
        attach_location_embedding(
            legacy_model,
            "embedding",
            {"Alpha": 0, "Missing": 1, "cls": 2},
            annotation_path,
            "protein",
        )

        with self.assertRaisesRegex(RuntimeError, "missing required"):
            load_component_state_dict(
                legacy_model, legacy_state, "adt_model"
            )

        with self.assertWarnsRegex(UserWarning, "legacy checkpoint"):
            report = load_component_state_dict(
                legacy_model,
                legacy_state,
                "adt_model",
                allow_legacy_location=True,
            )

        self.assertEqual(report["prefix"], "module.adt_model.")
        self.assertEqual(
            report["legacy_location_keys"],
            ("embedding.location_embedding.weight",),
        )
        self.assertTrue(report["legacy_location_checkpoint"])
        self.assertEqual(len(report["legacy_location_state_keys"]), 7)
        self.assertEqual(
            legacy_model.embedding.location_embedding.weight.count_nonzero().item(), 0
        )

    def test_component_loader_reports_each_legacy_location_embedding(self) -> None:
        annotation_path = self.write(
            "multi_legacy.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n",
        )
        vocabulary = {"Alpha": 0, "Missing": 1, "cls": 2}
        trained = MultiEmbeddingModel()
        restored = MultiEmbeddingModel()
        for model in (trained, restored):
            attach_location_embedding(
                model.first,
                "embedding",
                vocabulary,
                annotation_path,
                "protein",
            )
            attach_location_embedding(
                model.second,
                "embedding",
                vocabulary,
                annotation_path,
                "protein",
            )
        checkpoint = {
            key: value.detach().clone()
            for key, value in trained.state_dict().items()
            if not (
                key.startswith("second.embedding.")
                and key != "second.embedding.weight"
            )
        }

        with self.assertWarnsRegex(UserWarning, "legacy checkpoint"):
            report = load_component_state_dict(
                restored,
                checkpoint,
                "rna_model",
                allow_legacy_location=True,
            )

        self.assertTrue(report["legacy_location_checkpoint"])
        self.assertEqual(
            report["legacy_location_embeddings"], ("second.embedding",)
        )
        self.assertEqual(len(report["legacy_location_state_keys"]), 7)

    def test_component_loader_prefers_branch_with_location_state(self) -> None:
        annotation_path = self.write(
            "location_branch.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n",
        )
        vocabulary = {"Alpha": 0, "Missing": 1, "cls": 2}
        trained = EmbeddingWithAuxiliaryLayers()
        restored = EmbeddingWithAuxiliaryLayers()
        attach_location_embedding(
            trained, "embedding", vocabulary, annotation_path, "protein"
        )
        attach_location_embedding(
            restored, "embedding", vocabulary, annotation_path, "protein"
        )
        with torch.no_grad():
            trained.embedding.location_embedding.weight[1:].fill_(9.0)
        trained_state = trained.state_dict()
        checkpoint = {
            # This direct branch has more shape-compatible tensors, but no
            # location state and must not erase the trained location table.
            **{
                key: value.detach().clone()
                for key, value in trained_state.items()
                if key == "embedding.weight" or key.startswith("auxiliary.")
            },
            **{
                "rna_model." + key: value.detach().clone()
                for key, value in trained_state.items()
                if key.startswith("embedding.")
            },
        }

        report = load_component_state_dict(
            restored, checkpoint, "rna_model", allow_partial=True
        )

        self.assertEqual(report["prefix"], "rna_model.")
        torch.testing.assert_close(
            restored.embedding.location_embedding.weight,
            trained.embedding.location_embedding.weight,
        )

    def test_combined_checkpoint_component_detection(self) -> None:
        direct = {
            "rna_model.encoder.weight": torch.zeros(1),
            "adt_model.adt_model.token_emb.weight": torch.zeros(1),
        }
        distributed_nested = {
            "state_dict": {
                "module.rna_model.encoder.weight": torch.zeros(1),
                "module.adt_model.adt_model.token_emb.weight": torch.zeros(1),
            }
        }
        bare_rna_state = {"encoder.weight": torch.zeros(1)}

        for checkpoint in (direct, distributed_nested):
            self.assertTrue(checkpoint_contains_component(checkpoint, "rna_model"))
            self.assertTrue(checkpoint_contains_component(checkpoint, "adt_model"))
        self.assertFalse(checkpoint_contains_component(bare_rna_state, "adt_model"))

    def test_location_state_roundtrip_is_strict_and_reproducible(self) -> None:
        annotation_path = self.write(
            "roundtrip.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n"
            "protein\tBeta\tcytoplasm\n",
        )
        vocabulary = {"Alpha": 0, "Beta": 1, "cls": 2}
        first = TinyEmbeddingModel()
        second = TinyEmbeddingModel()
        attach_location_embedding(first, "embedding", vocabulary, annotation_path, "protein")
        attach_location_embedding(second, "embedding", vocabulary, annotation_path, "protein")
        with torch.no_grad():
            first.embedding.location_embedding.weight[1:].copy_(
                torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
            )
        state = copy.deepcopy(first.state_dict())

        incompatible = second.load_state_dict(state, strict=True)

        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])
        self.assertIn("embedding.location_embedding.weight", state)
        self.assertIn("embedding.token_location_ids", state)
        self.assertIn("embedding.fusion_scale", state)
        self.assertIn("embedding.max_locations_per_token", state)
        self.assertIn("embedding.location_checkpoint_version", state)
        self.assertIn("embedding.location_vocabulary_sha256", state)
        self.assertIn("embedding.token_vocabulary_sha256", state)
        inputs = torch.tensor([[0, 1, 2]])
        torch.testing.assert_close(first.embedding(inputs), second.embedding(inputs))

    def test_location_checkpoint_rejects_reordered_token_vocabulary(self) -> None:
        annotation_path = self.write(
            "same_locations.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n"
            "protein\tBeta\tnucleus\n",
        )
        trained = TinyEmbeddingModel()
        reordered = TinyEmbeddingModel()
        attach_location_embedding(
            trained,
            "embedding",
            {"Alpha": 0, "Beta": 1, "cls": 2},
            annotation_path,
            "protein",
        )
        attach_location_embedding(
            reordered,
            "embedding",
            {"Beta": 0, "Alpha": 1, "cls": 2},
            annotation_path,
            "protein",
        )
        self.assertTrue(
            torch.equal(
                trained.embedding.token_location_ids,
                reordered.embedding.token_location_ids,
            )
        )

        with self.assertRaisesRegex(RuntimeError, "token_vocabulary differs"):
            reordered.load_state_dict(trained.state_dict(), strict=True)

    def test_location_checkpoint_rejects_wrong_sidecar_mapping(self) -> None:
        first_path = self.write(
            "mapping_first.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n"
            "protein\tBeta\tcytoplasm\n",
        )
        wrong_path = self.write(
            "mapping_wrong.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tcytoplasm\n"
            "protein\tBeta\tnucleus\n",
        )
        vocabulary = {"Alpha": 0, "Beta": 1, "cls": 2}
        trained = TinyEmbeddingModel()
        configured_wrongly = TinyEmbeddingModel()
        attach_location_embedding(
            trained, "embedding", vocabulary, first_path, "protein"
        )
        attach_location_embedding(
            configured_wrongly, "embedding", vocabulary, wrong_path, "protein"
        )

        with self.assertRaisesRegex(RuntimeError, "token_location_ids differs"):
            configured_wrongly.load_state_dict(trained.state_dict(), strict=True)

    def test_location_checkpoint_rejects_wrong_location_vocabulary(self) -> None:
        first_path = self.write(
            "vocabulary_first.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n"
            "protein\tBeta\tcytoplasm\n",
        )
        wrong_path = self.write(
            "vocabulary_wrong.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tplasma membrane\n"
            "protein\tBeta\tcytoplasm\n",
        )
        vocabulary = {"Alpha": 0, "Beta": 1, "cls": 2}
        trained = TinyEmbeddingModel()
        configured_wrongly = TinyEmbeddingModel()
        attach_location_embedding(
            trained, "embedding", vocabulary, first_path, "protein"
        )
        attach_location_embedding(
            configured_wrongly, "embedding", vocabulary, wrong_path, "protein"
        )

        with self.assertRaisesRegex(RuntimeError, "location_vocabulary differs"):
            configured_wrongly.load_state_dict(trained.state_dict(), strict=True)

    def test_location_checkpoint_rejects_wrong_scale_and_max_locations(self) -> None:
        annotation_path = self.write(
            "settings.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n"
            "protein\tBeta\tcytoplasm\n",
        )
        vocabulary = {"Alpha": 0, "Beta": 1, "cls": 2}
        trained = TinyEmbeddingModel()
        attach_location_embedding(
            trained,
            "embedding",
            vocabulary,
            annotation_path,
            "protein",
            fusion_scale=1.0,
            max_locations_per_token=8,
        )
        state = copy.deepcopy(trained.state_dict())

        wrong_scale = TinyEmbeddingModel()
        attach_location_embedding(
            wrong_scale,
            "embedding",
            vocabulary,
            annotation_path,
            "protein",
            fusion_scale=0.5,
            max_locations_per_token=8,
        )
        with self.assertRaisesRegex(RuntimeError, "fusion_scale differs"):
            wrong_scale.load_state_dict(state, strict=True)

        wrong_maximum = TinyEmbeddingModel()
        attach_location_embedding(
            wrong_maximum,
            "embedding",
            vocabulary,
            annotation_path,
            "protein",
            fusion_scale=1.0,
            max_locations_per_token=0,
        )
        with self.assertRaisesRegex(RuntimeError, "max_locations_per_token differs"):
            wrong_maximum.load_state_dict(state, strict=True)

    def test_location_checkpoint_without_sidecar_configuration_is_rejected(self) -> None:
        annotation_path = self.write(
            "sidecar_required.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n",
        )
        vocabulary = {"Alpha": 0, "Missing": 1, "cls": 2}
        trained = TinyEmbeddingModel()
        attach_location_embedding(
            trained, "embedding", vocabulary, annotation_path, "protein"
        )
        checkpoint = {
            "module.adt_model." + key: value.detach().clone()
            for key, value in trained.state_dict().items()
        }

        with self.assertRaisesRegex(RuntimeError, "exact subcellular_locations.tsv"):
            load_component_state_dict(
                TinyEmbeddingModel(), checkpoint, "adt_model"
            )

    def test_incomplete_location_checkpoint_metadata_is_rejected(self) -> None:
        annotation_path = self.write(
            "incomplete.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n",
        )
        vocabulary = {"Alpha": 0, "Missing": 1, "cls": 2}
        trained = TinyEmbeddingModel()
        restored = TinyEmbeddingModel()
        attach_location_embedding(
            trained, "embedding", vocabulary, annotation_path, "protein"
        )
        attach_location_embedding(
            restored, "embedding", vocabulary, annotation_path, "protein"
        )
        incomplete_state = copy.deepcopy(trained.state_dict())
        del incomplete_state["embedding.location_vocabulary_sha256"]

        with self.assertRaisesRegex(RuntimeError, "metadata is incomplete"):
            restored.load_state_dict(incomplete_state, strict=True)

    def test_location_checkpoint_without_token_vocabulary_digest_is_rejected(self) -> None:
        annotation_path = self.write(
            "missing_token_digest.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n",
        )
        vocabulary = {"Alpha": 0, "Missing": 1, "cls": 2}
        trained = TinyEmbeddingModel()
        restored = TinyEmbeddingModel()
        attach_location_embedding(
            trained, "embedding", vocabulary, annotation_path, "protein"
        )
        attach_location_embedding(
            restored, "embedding", vocabulary, annotation_path, "protein"
        )
        incomplete_state = copy.deepcopy(trained.state_dict())
        del incomplete_state["embedding.token_vocabulary_sha256"]

        with self.assertRaisesRegex(
            RuntimeError, "token_vocabulary_sha256"
        ):
            restored.load_state_dict(incomplete_state, strict=True)

    def test_sidecar_resolution_and_artifacts(self) -> None:
        annotation_path = self.write(
            "source.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tBeta\tplasma membrane\n"
            "protein\tAlpha\tnucleus\n",
        )
        annotations = load_location_annotations(annotation_path)
        location_index = build_location_index(
            {"Alpha": 0, "Beta": 1, "cls": 2}, annotations, "protein"
        )
        model_directory = self.root / "checkpoint"

        sidecar, manifest = save_location_artifacts(
            annotations, [location_index], model_directory
        )

        self.assertEqual(
            resolve_location_annotation_file(None, model_directory), sidecar.resolve()
        )
        explicit = self.write(
            "explicit.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tcytoplasm\n",
        )
        self.assertEqual(
            resolve_location_annotation_file(explicit, model_directory), explicit.resolve()
        )
        normalized_lines = sidecar.read_text(encoding="utf-8").splitlines()
        self.assertEqual(
            normalized_lines,
            [
                "feature_type\tfeature_id\tsubcellular_location",
                "protein\tAlpha\tnucleus",
                "protein\tBeta\tplasma membrane",
            ],
        )
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema_version"], 2)
        self.assertEqual(payload["missing_location_behavior"], "zero vector")
        self.assertEqual(payload["source_annotation_sha256"], annotations.sha256)
        self.assertEqual(
            payload["normalized_sidecar_sha256"],
            annotations.normalized_sha256,
        )
        self.assertEqual(
            payload["modalities"][0]["annotation_source_sha256"],
            annotations.sha256,
        )
        self.assertEqual(
            payload["modalities"][0]["token_vocabulary_sha256"],
            location_index.token_vocabulary_sha256,
        )
        self.assertEqual(payload["modalities"][0]["annotated_token_count"], 2)

        # Re-saving identical metadata is safe and idempotent.
        self.assertEqual(
            save_location_artifacts(
                annotations, [location_index], model_directory
            ),
            (sidecar, manifest),
        )

        original_sidecar = sidecar.read_text(encoding="utf-8")
        original_manifest = manifest.read_text(encoding="utf-8")
        incompatible_path = self.write(
            "incompatible.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tcytoplasm\n",
        )
        incompatible_annotations = load_location_annotations(incompatible_path)
        incompatible_index = build_location_index(
            {"Alpha": 0, "Beta": 1, "cls": 2},
            incompatible_annotations,
            "protein",
        )
        with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
            save_location_artifacts(
                incompatible_annotations,
                [incompatible_index],
                model_directory,
            )
        self.assertEqual(sidecar.read_text(encoding="utf-8"), original_sidecar)
        self.assertEqual(manifest.read_text(encoding="utf-8"), original_manifest)

    def test_automatic_sidecar_requires_a_valid_manifest(self) -> None:
        model_directory = self.root / "automatic_sidecar"
        model_directory.mkdir()
        sidecar = model_directory / "subcellular_locations.tsv"
        sidecar.write_text(
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(FileNotFoundError, "both"):
            resolve_location_annotation_file(None, model_directory)

        annotations = load_location_annotations(sidecar)
        location_index = build_location_index(
            {"Alpha": 0, "Missing": 1, "cls": 2}, annotations, "protein"
        )
        manifest = model_directory / "subcellular_location_manifest.json"
        manifest.unlink(missing_ok=True)
        sidecar.unlink()
        save_location_artifacts(
            annotations, [location_index], model_directory
        )
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        payload["normalized_sidecar_sha256"] = "0" * 64
        manifest.write_text(json.dumps(payload), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "does not match"):
            resolve_location_annotation_file(None, model_directory)

        payload["normalized_sidecar_sha256"] = hashlib.sha256(
            sidecar.read_bytes()
        ).hexdigest()
        payload["schema_version"] = SCHEMA_VERSION + 1
        manifest.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unsupported.*schema"):
            resolve_location_annotation_file(None, model_directory)

        manifest.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "JSON object"):
            resolve_location_annotation_file(None, model_directory)

        del payload["schema_version"]
        manifest.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unsupported.*schema"):
            resolve_location_annotation_file(None, model_directory)

        with self.assertRaises(FileNotFoundError):
            resolve_location_annotation_file("", model_directory)

    def test_model_lookup_does_not_share_storage_with_location_index(self) -> None:
        annotation_path = self.write(
            "independent_lookup.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n",
        )
        model = TinyEmbeddingModel()
        index = attach_location_embedding(
            model,
            "embedding",
            {"Alpha": 0, "Missing": 1, "cls": 2},
            annotation_path,
            "protein",
        )

        self.assertNotEqual(
            index.token_location_ids.data_ptr(),
            model.embedding.token_location_ids.data_ptr(),
        )
        original_index = index.token_location_ids.clone()
        model.embedding.token_location_ids.zero_()
        torch.testing.assert_close(index.token_location_ids, original_index)

    def test_artifact_preflight_does_not_create_half_a_pair(self) -> None:
        annotation_path = self.write(
            "preflight.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n",
        )
        annotations = load_location_annotations(annotation_path)
        location_index = build_location_index(
            {"Alpha": 0, "Missing": 1, "cls": 2}, annotations, "protein"
        )
        output_directory = self.root / "preflight_output"
        output_directory.mkdir()
        manifest = output_directory / "subcellular_location_manifest.json"
        manifest.write_text("incompatible\n", encoding="utf-8")

        with self.assertRaisesRegex(FileExistsError, "incomplete"):
            save_location_artifacts(
                annotations, [location_index], output_directory
            )

        self.assertFalse(
            (output_directory / "subcellular_locations.tsv").exists()
        )
        self.assertEqual(manifest.read_text(encoding="utf-8"), "incompatible\n")

    def test_location_unaware_run_rejects_stale_artifacts(self) -> None:
        output_directory = self.root / "stale_output"
        output_directory.mkdir()
        ensure_location_artifacts_absent(output_directory)

        stale_sidecar = output_directory / "subcellular_locations.tsv"
        stale_sidecar.write_text("stale\n", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "stale metadata"):
            ensure_location_artifacts_absent(output_directory)

    def test_location_artifacts_are_not_added_beside_an_existing_model(self) -> None:
        annotation_path = self.write(
            "new_locations.tsv",
            "feature_type\tfeature_id\tsubcellular_location\n"
            "protein\tAlpha\tnucleus\n",
        )
        annotations = load_location_annotations(annotation_path)
        location_index = build_location_index(
            {"Alpha": 0, "Missing": 1, "cls": 2}, annotations, "protein"
        )
        output_directory = self.root / "legacy_checkpoint_output"
        output_directory.mkdir()
        (output_directory / "model.pt").write_bytes(b"legacy checkpoint")

        with self.assertRaisesRegex(FileExistsError, "existing checkpoint"):
            save_location_artifacts(
                annotations, [location_index], output_directory
            )
        self.assertFalse(
            (output_directory / "subcellular_locations.tsv").exists()
        )
        self.assertFalse(
            (output_directory / "subcellular_location_manifest.json").exists()
        )


if __name__ == "__main__":
    unittest.main()

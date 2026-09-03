import torch.nn as nn


class CombinedModel(nn.Module):
    """Combined model integrating RNA and ADT models."""
    def __init__(self, main_model, sub_model):
        super(CombinedModel, self).__init__()
        self.rna_model = main_model
        self.adt_model = sub_model

    def forward(
        self,
        input_gene_ids,
        input_values,
        species_values,
        src_key_padding_mask,
        adt_data,
        adt_values,
        *,
        batch_labels=None,
        CLS=False,
        CCE=False,
        MVC=False,
        ECS=False,
        do_sample=False,
        output_atten=False,
    ):
        """Run both branches through one call so DDP can synchronize gradients."""

        output_dict, transformer_out = self.rna_model(
            input_gene_ids,
            input_values,
            species_values,
            src_key_padding_mask=src_key_padding_mask,
            batch_labels=batch_labels,
            CLS=CLS,
            CCE=CCE,
            MVC=MVC,
            ECS=ECS,
            do_sample=do_sample,
        )
        adt_outputs = self.adt_model(
            adt_data,
            transformer_out,
            src_key_padding_mask,
            adt_values,
            output_atten=output_atten,
        )
        return output_dict, adt_outputs

"""Actual mask-token inference with the ORIGINAL residue support preserved."""
import torch


def masked_prediction(model, original, selections):
    if model.training:
        raise ValueError('Mask evaluation requires model.eval()')
    if model.tokenizer.mask_token_id is None:
        raise ValueError('Tokenizer has no mask token')
    if len(selections) != len(original['branches']):
        raise ValueError('One selection mask is required per input branch')
    encoded = []
    for branch, chosen in zip(original['branches'], selections):
        support = branch['valid_mask']
        if chosen.shape != support.shape or bool((chosen & ~support).any()):
            raise ValueError('Selected padding/special token or wrong shape')
        ids = branch['input_ids'].clone()
        ids[chosen] = int(model.tokenizer.mask_token_id)
        outputs = model.plm(input_ids=ids, attention_mask=branch['attention_mask'],
                            output_hidden_states=True, return_dict=True)
        hidden = outputs.hidden_states[-1]
        # Do not infer support from masked ids: MASK is a special token but its
        # coordinate remains a residue in adapter, selector, pooling and labels.
        if model.local_adapter is not None:
            hidden = model.local_adapter(hidden, support)
        scores = model.selector(hidden, support)
        encoded.append((hidden, scores, support))
    if len(encoded)==2:
        pools = [model.rationale_pool(*x) for x in encoded]
        pred = model.head(model.dropout(model.pair_fusion(*pools)))
        return pred.squeeze(-1) if model.output_dim==1 else pred
    return model.predict_hidden(*encoded[0])

"""Warm-start appended card and entity embeddings from related tokens."""

import torch


VOCAB_EXTENSION = "archer-queen-evolution-and-barbarian-king"


@torch.no_grad()
def warm_start_vocab(model, checkpoint, tables):
    if checkpoint.get("vocab_extension") == VOCAB_EXTENSION:
        return

    card_ids = tables.cards.ids
    object_ids = tables.objects.ids
    embeddings = model.step_encoder.embed.tables
    for name, parent in (("archerqueenev1", "archerqueen"), ("barbarianking", "goldenknight")):
        new_id, parent_id = card_ids[name], card_ids[parent]
        embeddings["t_card"].weight[new_id].copy_(embeddings["t_card"].weight[parent_id])
        model.priv_card.weight[new_id].copy_(model.priv_card.weight[parent_id])
        if tables.cards.base_id(new_id) == new_id:
            embeddings["t_base"].weight[new_id].copy_(embeddings["t_base"].weight[parent_id])

    for name, parent in (
        ("ArcherQueen_EV1", "ArcherQueen"),
        ("ArcherQueen_EV1_Arrow", "ArcherQueenArrow"),
        ("ArcherQueen_EV1_Ranger", "Archer"),
        ("ArcherQueen_EV1_Ranger_Arrow", "ArcherArrow"),
        ("BarbarianKing", "GoldenKnight"),
    ):
        weight = embeddings["t_obj"].weight
        weight[object_ids[name]].copy_(weight[object_ids[parent]])

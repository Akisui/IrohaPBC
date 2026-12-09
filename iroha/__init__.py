"""Iroha: line-typed neighborhood context for paint-bucket colorization of line art, and the
region matchers Aoba (frozen DINOv3) and Momiji (+ a LoRA-adapted DINOv3 view).

    iroha.data       reading a dataset in the PaintBucket format (regions, line types, labels)
    iroha.protocols  which frames of a clip are painted references (K-1, K-2, K-all, Adj)
    iroha.contacts   the contact graph: which regions touch, and through which type of line
    iroha.update     direct matching, neighbor colors, temporal links, the update rounds (Iroha) and view fusion
    iroha.views      the frozen and the fine-tuned DINOv3 views of a region
    iroha.metrics    the five metrics of the PaintBucket benchmark
"""

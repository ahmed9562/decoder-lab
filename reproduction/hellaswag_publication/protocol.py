"""Independent evaluation budget, without mutating training configuration."""

EVALUATION_BATCH = 4
EVALUATION_BATCHES = 40


def evaluate_loss(context):
    from decoderlab.evaluation.validation import estimate_loss

    return estimate_loss(
        context.raw_model,
        context.train_ds,
        context.val_ds,
        EVALUATION_BATCHES,
        EVALUATION_BATCH,
        context.device,
    )

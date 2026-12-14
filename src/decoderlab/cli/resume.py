"""Resume DecoderLab from a saved full training checkpoint."""

import argparse

from decoderlab.config import load_config
from decoderlab.training.train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    model, training, resume = load_config(args.config)
    if resume is None or model is not None or training is not None:
        parser.error("Resume config must contain only a resume section")
    train(resume_config=resume)


if __name__ == "__main__":
    main()

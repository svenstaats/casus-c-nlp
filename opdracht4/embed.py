"""
Generate token embeddings using Continuous Bag-of-Words (CBOW)
"""

import argparse
from nlp import Embedding

def main():
    """
    Parse command-line arguments and generate token embeddings
    """

    parser = argparse.ArgumentParser(description="Generate token embeddings using CBOW.")

    # Add the required input files
    parser.add_argument(
        "tok_file",
        help= "Path to the input .tok file"
    )

    parser.add_argument(
        "enc_file",
        help= "Path to the corresponding .enc file"
    )

    # Add the model parameters
    parser.add_argument(
        "-n",
        type=int,
        required=True,
        help= "Number of context tokens on each side of the target token"
    )

    parser.add_argument(
        "--hidden-neurons",
        type=int,
        required=True,
        help= "Number of neurons in the hidden layer"
    )

    # Parse the command-line arguments
    args = parser.parse_args()

    # Initialize the embedding model
    embedding = Embedding()

    # Process the input files and generate embeddings
    embedding.process_file_cbow(
        args.tok_file,
        args.enc_file,
        args.n,
        args.hidden_neurons
    )

if __name__== "__main__":
    main()
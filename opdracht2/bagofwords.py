"""
Generate Bag-of-Words encodings from one or more text files using multi-hot,
frequency of TF-IDF encoding. Create a shared vocabulary or reuse an existing
vocabulary file and save the encodings as .bow files.
"""

import argparse
from nlp import BagOfWords

def main():
    """
    Parse command-line arguments and generate Bag-of-Words encodings using the selected
    encoding type and vocabulary settings.
    """

    # Define command-line arguments
    parser = argparse.ArgumentParser(description=" Generate Bag-of-Words encodings from text files.")

    parser.add_argument("files", nargs="+", help="Paths to the text files.")

    parser.add_argument("--encoding", choices=["multi-hot", "frequency", "tf-idf"], 
                        required=True, help="Type of bag-of-words encoding, choose from 'multi-hot', 'frequency', or 'tf-idf'.")

    parser.add_argument("--max-tokens", type=int, default=1000,
                        help="Maximum number of tokens to include in the vocabulary (default: 1000).")

    parser.add_argument("--vocabulary", type=str, default=None, help="Path to an existing vocabulary file (.enc file)")

    # Parse the command-line arguments
    args = parser.parse_args()

    # Initialize the BagOfWords object
    bow = BagOfWords()
    tokens = None

    # Load tokens from an existing vocabulary if provided
    if args.vocabulary is not None:
        tokens = [
            token for index, token
            in bow.tokenizer.read_enc_file(args.vocabulary)
        ]

    # Process the input files using the selected encoding and vocabulary settings
    bow.process_files(args.files, args.encoding, args.max_tokens, tokens)

if __name__ == "__main__":
    main()


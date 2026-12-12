"""
Implements Tokenizer class as a cmd line tool. Contains help options "-h" or "--h" for more info.
"""

if __name__ == "__main__":
    import argparse
    from nlp import Tokenizer

    tokenizer = Tokenizer()

    # https://docs.python.org/3/library/argparse.html#subcommands
    # create top level parsers
    top_parser = argparse.ArgumentParser(prog="python -m opdracht1.tokenize")
    subparsers = top_parser.add_subparsers(help="Subcommands")

    # create individual subparsers
    # enc command parser
    enc_subparser = subparsers.add_parser("enc", 
                                          help="Create a *.enc file from a file with text (e.g. *.txt).\n"
                                          "An *.enc file contains values with its corresponding token.")
    enc_subparser.add_argument("txt_file", type=str, 
                               help="Path to the file with text to create the *.enc file from.")
    enc_subparser.add_argument("enc_file", type=str, 
                               help="Path the the *.enc file to create")
    enc_subparser.add_argument("-t", "--max_tokens", type=int, default=100, required=False,
                               help="Max amount of tokens allowed in the *.enc file. Default = 100")
    enc_subparser.add_argument("-p", "--min_pair_freq", type=int, default=2, required=False,
                               help="Pairs of characters are created if they are found atleast n amount of times together. Default = 2")
    # function
    enc_subparser.set_defaults(func=tokenizer.write_enc_file)

    # tok command parser
    tok_subparser = subparsers.add_parser("tok", 
                                          help="Create a *.tok file from a file of text (e.g. *.txt) with a corresponding *.enc file.\n" \
                                          "An *.tok file contains the tokenized text from the text file.")
    tok_subparser.add_argument("txt_file", type=str, 
                               help="Path to the file with text used in creating the *.tok file.")
    tok_subparser.add_argument("enc_file", type=str, 
                               help="Path to the *.enc file used in creating the *.tok file.")
    tok_subparser.add_argument("tok_file", type=str, 
                               help="Path to the *.tok file to create")
    # function
    tok_subparser.set_defaults(func=tokenizer.write_tok_file)

    # decode command parser
    decode_subparser = subparsers.add_parser("decode", 
                                             help="Decode a *.tok file using the information in a *.enc file.\n" \
                                             "The result is a file with text (e.g. *.txt)")
    # args
    decode_subparser.add_argument("txt_file", type=str, 
                                  help="Path to the text file to create.")
    decode_subparser.add_argument("enc_file", type=str, 
                                  help="Path to the *.enc file used in creating the decoded text file.")
    decode_subparser.add_argument("tok_file", type=str, 
                                  help="Path to the *.tok file used in creating the decoded text file.")
    # function
    decode_subparser.set_defaults(func=tokenizer.decode_tok_file)

    # get args from commandline
    args_namespace = top_parser.parse_args()

    # vars(args) gives all arguments as a dict, https://docs.python.org/3/library/argparse.html#the-namespace-object
    kwargs_dict = vars(args_namespace)

    # remove function from kwargs (= remove last key)
    keys_for_args = list(kwargs_dict.keys())[0:-1]
    kwargs_dict = {k: kwargs_dict[k] for k in keys_for_args}

    if args_namespace._get_kwargs():
        args_namespace.func(**kwargs_dict)

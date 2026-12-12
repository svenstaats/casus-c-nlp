"""
Implements Ngrammer class as a cmd line tool. See help options "-h" or "--help" for more info.
"""

if __name__ == "__main__":
    import argparse
    from nlp import Ngrammer

    # create parsers
    parser = argparse.ArgumentParser(prog="python -m opdracht3.ngram",
                                     description="""
                                     An n-gram language model wich trains on a *.tok file, with a user-specified 
                                     value of *n*, by cataloging which *n-1* tokens are followed by which final tokens,
                                     and with what probability. 
                                     Then, starting from an arbitrary beginning, this model can successively draw new 
                                     tokens based on the calculated probabilities. These generated tokens are written 
                                     to a new *.tok file.
                                     """)

    # add arguments
    parser.add_argument("tok_file", type=str,
                        help="Path to the *.tok file to train n-gram language model on.")
    parser.add_argument("n", type=int,
                        help="Amount of tokens to use in the ngram (e.g. n=2 bigram, n=3 trigram).")
    parser.add_argument("-t", "--max_tokens", type=int, default=100, required=False,
                        help="Max amount of tokens allowed in the *.tok file to generate. Default = 100.")
    parser.add_argument("generated_tok_file", type=str,
                        help="Path to the *.tok file to generate.")

    # get args from commandline
    args_namespace = parser.parse_args()
    # vars(args) gives all arguments as a dict, https://docs.python.org/3/library/argparse.html#the-namespace-object
    kwargs_dict = vars(args_namespace)

    # Ngrammer functionality
    ngrammer = Ngrammer()
    # read the tok file
    tokens = ngrammer.read_tok_file(kwargs_dict["tok_file"])
    # generate list of tokens
    generated_tokens = ngrammer.generate_tokens(tokens, kwargs_dict["n"], kwargs_dict["max_tokens"])
    # write generated tokens to file
    ngrammer.write_generated_tok_file(generated_tokens, kwargs_dict["generated_tok_file"])

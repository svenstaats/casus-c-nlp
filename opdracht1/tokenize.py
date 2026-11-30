"""
TODO
"""


import sys
import re
from collections import Counter


class Tokenizer():
    """
    TODO
    """
    # used in bpe to skip pairs with non word characters (spaces, punctuation, etc.)
    non_word_char_pattern = re.compile(r"\W+") # plus means one or more characters

    def read_text_file(self, path):
        """
        TODO
        """
        with open(mode = "r", file = path) as file:
            for line in file:
                line = line.strip().lower()
                yield line


    def initialize_splits(self, lines):
        for line in lines:
            for char in list(line):
                yield char


    def update_splits(self, splits, tokens):
        """
        TODO pydoc
        """
        # empty list to append new splits to
        new_splits = []

        # if a new pair is made, the next split should be skipped
        skip_split = False

        for i in range(0, len(splits)):
            # if a new pair was last iteration with using this split, it should be skipped
            if skip_split:
                skip_split = False
                continue

            # if next split is out of index, stop
            if i+1 >= len(splits):
                new_splits.append(splits[i])
                return new_splits

            # create pair of current split with the next split
            pair = splits[i] + splits[i+1]

            # if the pair is a token, add the new pair to the new splits list
            if pair in tokens:
                new_splits.append(pair)
                # next split is already used, so skip it
                skip_split = True
            # if pair is not a token, dont do anything the pair and just add the split to the new list
            else:
                new_splits.append(splits[i])
                skip_split = False

        return new_splits


    def bpe(self, splits, tokens, max_tokens, min_pair_frequency = 2):
        """
        TODO

        by default, a pair needs to be found atleast 2 times. 
        a frequency of 1 (or less) would make everything pair together if max_tokens allows it.
        """
        if len(tokens) < max_tokens:
            pair_frequencies = Counter()
            for i in range(0, len(splits)-1):
                # get frequencies of each split
                pair = splits[i] + splits[i+1]
                # pairs cannot have spaces in them! so skip these pairs
                if re.search(self.non_word_char_pattern, pair):
                    continue
                pair_frequencies[pair] += 1

            most_common_value = pair_frequencies.most_common(1)[0][0]
            most_common_frequency = pair_frequencies.most_common(1)[0][1]

            if min_pair_frequency >= most_common_frequency:
                return

            tokens.append(most_common_value)
            splits = self.update_splits(splits, tokens)

            self.bpe(splits, tokens, max_tokens, min_pair_frequency)


    def write_enc_file(self, txt_path, enc_path, max_tokens = 100, min_pair_frequency = 2):

        # stores tokens and initial splits
        lines = self.read_text_file(txt_path)

        splits = []
        tokens = []
        for split in self.initialize_splits(lines):
            splits.append(split)
            # initialize tokens
            if len(tokens) < max_tokens and not split in tokens:
                tokens.append(split)


        # create pairs where possible, based on user desired minimum
        self.bpe(splits = splits, tokens = tokens,
                 max_tokens = max_tokens, 
                 min_pair_frequency = min_pair_frequency)

        with open(mode = "w", file = enc_path) as file:
            for i, token in enumerate(tokens):
                file.write(f"{i}\t\"{token}\"\n")


    def read_enc_file(self, enc_path):
        with open(mode = "r", file = enc_path) as file:
            for line in file:
                # this assumes that the enc file is ordered, starting at zero
                line = line.strip().split("\t")
                value = line[0]
                token = line[1].strip("\"") # strip removes surrounding quotes
                yield value, token


    def write_tok_file(self, txt_path, enc_path, tok_path):
        # dict to add the found tokens to
        enc_tokens = {token : value for value, token in self.read_enc_file(enc_path)}

        # amount of tokens made below should be equal to the amount of tokens in the enc file
        max_tokens = len(enc_tokens)

        # used for updating splits
        tokens = list(enc_tokens.values())

        token_line_counter = 0
        with open(mode = "w", file = tok_path) as file:

            # get initial splits from the text
            lines = self.read_text_file(txt_path)
            for line in lines:
                splits = [char for char in list(line)]

                # update splits based on tokens from the enc file
                splits = self.update_splits(splits, tokens)

                # get value of each token
                values = [enc_tokens[split] for split in splits]
                # seperate values with a comma
                values_string = ",".join(values)
                file.writelines(values_string)
                file.write("\n")


    def decode_tok_file(self, txt_path, enc_path, tok_path):
        # dict to add the found tokens to
        enc_tokens = {value : token for value, token in self.read_enc_file(enc_path)}

        # list of list of tokens from each line in the tok file
        # this way each line can be seperated by an enter, same as the original text file
        found_tokens = []
        with open(mode = "r", file = tok_path) as file:
            for line in file:
                values = line.strip().split(",")

                # convert values to tokens, and append the list of tokens to the list
                found_tokens.append(enc_tokens[value] for value in values)


        with open(mode = "w", file = txt_path) as file:
            for token_list in found_tokens:
                file.writelines(token_list)
                file.write("\n")


if __name__ == "__main__":
    file = sys.argv[1]

    max_tokens = 100
    min_pair_frequency = 1
    tokenizer = Tokenizer()

    tokenizer.write_enc_file(file, "testje.enc", max_tokens = max_tokens, min_pair_frequency = min_pair_frequency)
    tokenizer.write_tok_file(file, "testje.enc", "testje.tok")
    tokenizer.decode_tok_file("testje_decoded.txt", "testje.enc", "testje.tok")

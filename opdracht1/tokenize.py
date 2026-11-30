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
    # whole text split into tokens
    splits = []

    # e.g. ('a', 'b', 'ab')
    # list is used instead of a set, to make sure the same text file produces the same enc file (order matters)
    tokens = []

    # used in bpe to skip pairs with non word characters (spaces, punctuation, etc.)
    non_word_char_pattern = re.compile(r"\W+") # plus means one or more characters

    def read_textfile(self, path, max_tokens):
        """
        TODO
        """
        with open(mode = "r", file = path) as file:
            for line in file:
                line = line.strip().lower()

                for character in list(line):
                    # TODO: leestekens uitsluiten van splits!!
                    self.splits.append(character)
                    if len(self.tokens) < max_tokens and not character in self.tokens:
                        self.tokens.append(character)


    def update_splits(self):
        """
        TODO pydoc
        """
        # empty list to append new splits to
        new_splits = []

        # if a new pair is made, the next split should be skipped
        skip_split = False

        for i in range(0, len(self.splits)):

            # if a new pair was last iteration with using this split, it should be skipped
            if skip_split:
                skip_split = False
                continue

            # if next split is out of index, stop
            if i+1 >= len(self.splits):
                new_splits.append(self.splits[i])
                self.splits = new_splits
                return

            # create pair of current split with the next split
            pair = self.splits[i] + self.splits[i+1]

            # if the pair is a token, add the new pair to the new splits list
            if pair in self.tokens:
                new_splits.append(pair)
                # next split is already used, so skip it
                skip_split = True
            # if pair is not a token, dont do anything the pair and just add the split to the new list
            else:
                new_splits.append(self.splits[i])
                skip_split = False

        self.splits = new_splits


    def bpe(self, max_tokens, min_pair_frequency = 2):
        """
        TODO

        by default, a pair needs to be found atleast 2 times. 
        a frequency of 1 (or less) would make everything pair together if max_tokens allows it.
        """
        if len(self.tokens) < max_tokens:
            pair_frequencies = Counter()
            for i in range(0, len(self.splits)-1):
                # get frequencies of each split
                pair = self.splits[i] + self.splits[i+1]
                # pairs cannot have spaces in them! so skip these pairs
                if re.search(self.non_word_char_pattern, pair):
                    continue
                pair_frequencies[pair] += 1

            most_common_value = pair_frequencies.most_common(1)[0][0]
            most_common_frequency = pair_frequencies.most_common(1)[0][1]

            if min_pair_frequency >= most_common_frequency:
                return

            self.tokens.append(most_common_value)
            self.update_splits()

            self.bpe(max_tokens, min_pair_frequency)


    def write_enc(self, txt_path, enc_path, max_tokens = 100, min_pair_frequency = 2):

        # stores tokens and initial splits
        self.read_textfile(txt_path, max_tokens)

        # create pairs where possible, based on user desired minimum
        self.bpe(max_tokens = max_tokens, min_pair_frequency = min_pair_frequency)

        with open(mode = "w", file = enc_path) as file:
            for i, token in enumerate(self.tokens):
                file.write(f"{i}\t\"{token}\"\n")


    def read_enc(self, enc_path):
        with open(mode = "r", file = enc_path) as file:
            for line in file:
                # this assumes that the enc file is ordered, starting at zero
                line = line.strip().split("\t")
                value = line[0]
                token = line[1].strip("\"") # strip removes surrounding quotes
                yield value, token


    def write_tok(self, txt_path, enc_path, tok_path):
        # dict to add the found tokens to
        enc_tokens = {token : value for value, token in self.read_enc(enc_path)}

        # amount of tokens made below should be equal to the amount of tokens in the enc file
        max_tokens = len(enc_tokens)

        # stores tokens and initial splits
        self.read_textfile(txt_path, max_tokens)

        # create pairs where possible, based on max amount of tokens in the enc file
        # min_pair_frequency is set to 0, as it should stop when the amount of tokens matches that of the enc_file
        self.bpe(max_tokens = max_tokens, min_pair_frequency = 0)

        # prevents everything from being written in 1 line
        max_tokens_per_line = 15

        token_line_counter = 0
        with open(mode = "w", file = tok_path) as file:
            for split in self.splits:
                # write an enter every ten tokens
                if token_line_counter >= max_tokens_per_line:
                    file.write("\n")
                    token_line_counter = 0
                # if no enter, write a comma after every token
                elif token_line_counter > 0:
                    file.write(",")
                # get value of the split and write it
                value_of_token = enc_tokens[split]
                file.write(str(value_of_token))
                token_line_counter += 1


    def decode_tok(self, txt_path, enc_path, tok_path):
        # dict to add the found tokens to
        enc_tokens = {value : token for value, token in self.read_enc(enc_path)}

        # list of tokens from the tok file
        found_tokens = []
        with open(mode = "r", file = tok_path) as file:
            for line in file:
                values = line.strip().split(",")

                # convert values to tokens, and add to the list
                found_tokens.extend(enc_tokens[value] for value in values)


        with open(mode = "w", file = txt_path) as file:
            for token in found_tokens:
                file.write(token)


if __name__ == "__main__":
    file = sys.argv[1]

    max_tokens = 100
    min_pair_frequency = 1
    tokenizer = Tokenizer()

    tokenizer.write_enc(file, "testje.enc", max_tokens = max_tokens, min_pair_frequency = min_pair_frequency)
    tokenizer.write_tok(file, "testje.enc", "testje.tok")
    tokenizer.decode_tok("testje_decoded.txt", "testje.enc", "testje.tok")

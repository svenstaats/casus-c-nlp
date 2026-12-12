"""
Contains Tokenizer class, used for creating tokens from text, and text from tokens.
"""

import re
from collections import Counter
from typing import Generator


class Tokenizer():
    """
    Can be used to:
     - Create create tokens from a text file using byte pair encoding. The tokens and the values in a *.enc files.
     - Encode a text file into a new *.tok files using *.enc files.
     - Decode a *.tok file into a new text file using *.enc files.
    """
    # used in bpe to skip pairs with non word characters (spaces, punctuation, etc.)
    non_word_char_pattern = re.compile(r"\W+") # plus means one or more characters
    # used to get tokens from *.enc files
    # matches characters surrounded by double quotes. .strip("\"") does not work because it is greedy
    token_pattern = re.compile(r"\"+?(.+)\"+?")

    def read_text_file(self, path: str) -> Generator[str, None, None]:
        """
        Read a text file. Yield each line as a string.
        
        Parameters
        ----------
        path : string
            Path to the file, as string.

        Yields
        ------
        line : str
            Each line in the file, as string.
        """
        with open(mode = "r", file = path, encoding = "utf-8") as file:
            for line in file:
                line = line.strip()
                yield line


    def bpe(self, lines: list[str], max_tokens = 100, min_pair_freq = 2) -> list[str]:
        """
        Create a list of tokens from lines of text using byte pair encoding.
        The tokens are case insensitive (all is converted to lower case).

        Tokens are initialized from each unique character in the lines.  
        Then tokens are added from frequent pairs of tokens.  
        Tokens are added until:
        - The amount of tokens reaches **max_tokens** (default = 100).  
         OR 
        - The most common pair is less then **min_pair_freq** (default = 2).

        Parameters
        ----------
        lines : list[str]
            Lines of text, as a list of strings
        max_tokens : int
            Maximum amount of tokens bpe is allowed to make. Default = 100.
        min_pair_freq : int
            Minimum amount of times a pair needs to be found for it to be allowed to be token. Default = 2.
        
        Returns
        -------
        tokens : list[str]
            List of (unique) tokens, as strings.
        """
        # initialize and splits and tokens
        intial_splits = []
        initial_tokens = []

        # for each char in each line:
        for line in lines:
            for char in list(line):
                char = char.lower()
                # add char to splits
                intial_splits.append(char)
                # add char to tokens IF max_tokens is not reached AND it's not already in the tokens list
                # list is used instead of a set, because order matters for the *.enc files.
                if len(initial_tokens) < max_tokens and not char in initial_tokens:
                    initial_tokens.append(char)

        # combine pairs until:
        # - max_tokens is reached 
        # OR 
        # - the most common pair is less then min_pair_freq
        tokens = self.combine_pairs(intial_splits, initial_tokens, max_tokens, min_pair_freq)

        return tokens


    def combine_pairs(self, splits: list[str], tokens: list[str], max_tokens = 100, min_pair_freq = 2) -> list[str]:
        """
        Combine pairs of splits.  
        The most common pair is added to tokens.  
        The splits are then updated based on the new list of tokens.  

        This is repeated until:
         - The amount of tokens reaches **max_tokens** (default 100).  
         OR 
         - The most common pair is less then **min_pair_freq** (default 2).

        A frequency of 1 (or less) would make everything pair together if max_tokens allows it.
        
        Parameters
        ----------
        splits : list[str]
            List of splits, as strings. Each split should be a token.
        tokens : list[str]
            List of unique tokens, as strings.
        max_tokens : int
            Maximum amount of tokens bpe is allowed to make. Default = 100.
        min_pair_freq : int
            Minimum amount of times a pair needs to be found for it to be allowed to be token. Default = 2.

        Returns
        -------
        tokens : list[str]
            List of (unique) tokens, as strings.
        """
        # return if the amount of tokens is at the max
        if len(tokens) >= max_tokens:
            return tokens

        # create pairs of each split, with the frequency of each pair
        pair_frequencies = Counter()
        for i in range(0, len(splits)-1):
            # get frequencies of each split
            pair = splits[i] + splits[i+1]
            # pairs should not have non word characters in them, so skip these pairs
            # non word characters are stuff like spaces or punctation.
            if re.search(self.non_word_char_pattern, pair):
                continue
            pair_frequencies[pair] += 1

        most_common_value = pair_frequencies.most_common(1)[0][0]
        most_common_freq = pair_frequencies.most_common(1)[0][1]

        # return if no more pairs are allowed to combine
        if most_common_freq < min_pair_freq:
            return tokens

        # add new token
        tokens.append(most_common_value)
        # make a new updated list of splits taking the new token into consideration
        splits = self.update_splits(splits, most_common_value)

        # continue pairing until max_tokens is reached or until the most common pair is less then min_pair_freq
        return self.combine_pairs(splits, tokens, max_tokens, min_pair_freq)


    def update_splits(self, splits: list[str], new_token: str) -> list[str]:
        """
        Update a list of splits (strings), based on a new token. 
        Checks for each pair of splits, if they are the new token.
        If there is any pair of splits that is the new token, these splits are combined.

        Parameters
        ----------
        splits : list[str]
            List of splits, as strings. Each split should be a token.
        new_tokens : str
            The new token, as a string.
        
        Returns
        -------
        new_splits : list[str]
            A new list of splits taking the new token into consideration.
        """
        # empty list to append new splits to
        new_splits = []

        # if splits are combined, the split on the next iteration should be skipped
        skip_split = False

        for i in range(0, len(splits)):
            # if a new pair was made last iteration using this split, it should be skipped
            if skip_split:
                skip_split = False
                continue

            # if next split is out of index, stop
            if i+1 >= len(splits):
                new_splits.append(splits[i])
                return new_splits

            # create pair of current split with the next split
            pair = splits[i] + splits[i+1]

            # if the pair is the token, add the new pair to the new splits list
            if pair == new_token:
                new_splits.append(pair)
                # next split is already used, so skip it
                skip_split = True
            # if pair is not the new token, dont do anything the pair and just add the split to the new list
            else:
                new_splits.append(splits[i])
                skip_split = False

        return new_splits


    def write_enc_file(self, txt_file: str, enc_file: str, max_tokens = 100, min_pair_freq = 2) -> None:
        """
        Get the tokens from a text file, and write these tokens in a *.enc file.
        The *.enc file is tab seperated. 
        The first column contains the values, the second column contains the corresponding tokens.
        The tokens are case insensitive (all is converted to lower case).

        Parameters
        ----------
        txt_file : string
            Path to the text file as string, to create the *.enc file from.
        enc_file : string
            Path of the file with tokens (*.enc file) to create, as string.
        max_tokens : int
            Maximum amount of tokens allowed in the *.enc file. Default = 100.
        min_pair_freq : int
            Minimum amount of times a pair needs to be found for it to be allowed to be token. Default = 2.
        """
        # stores tokens and initial splits
        lines = self.read_text_file(txt_file)

        # create pairs where possible, based on user desired minimum
        tokens = self.bpe(lines = lines,
                          max_tokens = max_tokens, 
                          min_pair_freq = min_pair_freq)

        with open(mode = "w", file = enc_file, encoding = "utf-8") as file:
            for i, token in enumerate(tokens):
                file.write(f"{i}\t\"{token}\"\n")


    def read_enc_file(self, enc_file: str) -> Generator[tuple[str, str], None, None]:
        """
        Yield each value, token for each line in a *.enc file.
        The *.enc file has to be tab seperated. 
        The first column has to contain the values, and the second column has to contain the corresponding tokens.


        Parameters
        ----------
        enc_file : string
            Path to the file with tokens (*.enc file) to read, as string.
        
        Yields
        ------
        Each value (string), token (string) for each line in the *.enc file.

        """
        with open(mode = "r", file = enc_file, encoding = "utf-8") as file:
            for line in file:
                # this assumes that the enc file is ordered, starting at zero
                line = line.strip().split("\t")
                value = line[0]
                token_matchgroups = re.search(self.token_pattern, line[1])
                token = token_matchgroups[1]
                yield value, token


    def write_tok_file(self, txt_file: str, enc_file: str, tok_file: str) -> None:
        """
        Encode a text file based on the tokens in a *.enc file, and write the encoded output in a *.tok file.
        The tokens are case insensitive (all text is converted to lower case).

        Parameters
        ----------
        txt_file: str
            Path to the text file as string, to create the *.tok file from.
        enc_file: str
            Path to the file with tokens (*.enc file) to read, as string.
            The *.enc file is tab seperated. The first column contains the values, the second column contains the corresponding tokens.
        tok_file: str
            Path to the encoded file (*.tok file) to create, as string.
        """
        # dict to add the found tokens to
        enc_tokens = {token : value for value, token in self.read_enc_file(enc_file)}

        # used for updating splits
        tokens = list(enc_tokens.keys())

        with open(mode = "w", file = tok_file, encoding = "utf-8") as file:

            lines = self.read_text_file(txt_file)
            for line in lines:
                # if line is empty, write an empty line and continue early
                if line == "":
                    file.write("\n")
                    continue

                # get initial splits from the text
                splits = [char.lower() for char in list(line)]

                # update splits based on tokens from the enc file
                for token in tokens:
                    splits = self.update_splits(splits, token)

                # get value of each token
                values = [enc_tokens[split] for split in splits]
                # seperate values with a comma
                values_string = ",".join(values)
                file.writelines(values_string)
                file.write("\n")


    def decode_tok_file(self, txt_file: str, enc_file: str, tok_file: str) -> None:
        """
        Decode a *.tok file using the tokens in a *.enc file. Write the decoded text in a new text file.

        Parameters
        ----------
        txt_file: str
            Path to the text file to create, as string.
        enc_file: str
            Path to the file with tokens (*.enc file) to read, as string.
            The *.enc file is tab seperated. The first column contains the values, the second column contains the corresponding tokens.
        tok_file: str
            Path to the encoded file (*.tok file) to read and decode, as string.
        """
        # dict to add the found tokens to
        enc_tokens = {value : token for value, token in self.read_enc_file(enc_file)}

        # list of list of tokens from each line in the tok file
        # this way each line can be seperated by an enter, same as the original text file
        found_tokens = []
        with open(mode = "r", file = tok_file, encoding = "utf-8") as file:
            for line in file:
                values = line.strip().split(",")

                # only convert for non empty lines
                if values != [""]:
                    # convert values to tokens, and append the list of tokens to the list
                    found_tokens.append(enc_tokens[value] for value in values)


        with open(mode = "w", file = txt_file, encoding = "utf-8") as file:
            for token_list in found_tokens:
                file.writelines(token_list)
                file.write("\n")

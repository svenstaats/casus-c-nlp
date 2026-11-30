"""
TODO
"""


import sys
from collections import Counter


class Tokenize():
    """
    TODO
    """

    # empty dict to store all words. {word : count}
    word_counts = Counter()

    # whole text split into tokens
    splits = []

    # e.g. ('a', 'b', 'ab')
    tokens = set()

    def __init__(self, file):
        self.read_textfile(file)


    def read_textfile(self, path):
        """
        TODO
        """
        with open(mode = "r", file = path) as file:
            for line in file:
                words = line.lower().split()

                for word in words:
                    self.word_counts[word] += 1

                    # add characters to character list (splits), and to tokens
                    for character in list(word):
                        # TODO: leestekens uitsluiten van splits!!
                        self.splits.append(character)
                        self.tokens.add(character)


    def update_splits(self):
        """
        TODO pydoc
        """
        new_splits = []
        skip = False
        for i in range(1, len(self.splits)):
            if skip:
                skip = False
                continue
            # get frequencies of each split
            pair = self.splits[i-1] + self.splits[i]
            if pair in self.tokens:
                new_splits.append(pair)
                skip = True
            else:
                new_splits.append(self.splits[i-1])
                skip = False

        self.splits = new_splits


    def bpe(self, max_tokens):
        """
        TODO
        """
        if len(self.tokens) < max_tokens:
            pair_frequencies = Counter()
            for i in range(1, len(self.splits)):
                # get frequencies of each split
                pair = self.splits[i-1] + self.splits[i]
                pair_frequencies[pair] += 1

            most_common_value = pair_frequencies.most_common(1)[0][0]
            most_common_frequency = pair_frequencies.most_common(1)[0][1]

            if most_common_frequency <= 1:
                return

            self.tokens.add(most_common_value)
            self.update_splits()

            self.bpe(max_tokens)


if __name__ == "__main__":
    file = sys.argv[1]
    tokenize = Tokenize(file)
    tokenize.bpe(max_tokens = 100)
    print(tokenize.splits)
    print(tokenize.tokens)

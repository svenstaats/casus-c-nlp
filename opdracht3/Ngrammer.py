"""
TODO
"""
from collections import Counter


class Ngrammer():
    def read_tok_file(self, path: str) -> list[str]:
        """
        Read a *.tok file. Yields each line as a list of tokens.
        
        Parameters
        ----------
        path: string
            Path to the file, as string.

        Returns
        ------
        line: list[str]
            Each token in the file, as list of strings.
        """
        tokens = []
        with open(mode = "r", file = path, encoding = "utf-8") as file:
            for line in file:
                line_tokens = line.strip().split(",")
                tokens.extend(line_tokens)

        return tokens


    def get_ngram_counts(self, tokens: list[str], n: int) -> dict[tuple[str] : Counter[str:int]]:
        """
        Count for each n-gram, which n-1 tokens are followed by which final tokens.

        Parameters
        ----------
        tokens: list[str]
            List of tokens, as a list of strings.
        
        n: int
            Amount of tokens used in grams (e.g. n=2 bigram, n=3 trigram)
        
        Returns
        -------
        counts: dict[tuple[str] : Counter[str:int]]
            For each token, create and split the n-gram.
            e.g. n-gram n=3: ["1", "2", "3"] splits into ("1", "2") and "3".
            For each n-1 tokens, a Counter is created which count the amount of a times a certain final token is found.
            e.g. tokens = ["1", "2", "3"] with n=3 returns: {"1", "2" : Counter("3" : 1)}
        """
        ngram_counts = {}
        for idx in range(len(tokens) - (n-1)):
            # split ngram, e.g. n-gram n=3: ["1", "2", "3"] splits into ("1", "2") and "3".
            # convert list to tuple (list not allowed as dict key)
            n_min_1_tokens = tuple(tokens[idx: idx + n-1])  
            final_token = tokens[idx + n-1]

            # create a counter for the key if it has not been encountered yet
            if not ngram_counts.get(n_min_1_tokens):
                ngram_counts[n_min_1_tokens] = Counter()

            # increment the counter by one
            # counter.update("string") iterates over the string, so use +=1 instead
            ngram_counts[n_min_1_tokens][final_token] += 1
            
        return ngram_counts


    def get_ngram_probabilities(self, ngram_counts: dict[tuple[str] : Counter[str:int]]) -> dict[tuple[str] : dict[str:float]]:
        """
        For each ngram, convert the counts into probabilites.  

        Parameters
        ----------
        counts: dict[tuple[str] : Counter[str:int]]  
            For each n-1 tokens, a Counter counts the amount of a times a certain final token is found.  
            e.g. tokens = ["1", "2", "3"] with n=3: {"1", "2" : Counter("3" : 1)}  
        
        Returns
        -------
        counts: dict[tuple[str] : dict[str:float]]  
            For each n-1 tokens, a dict holds the probabilty for each possible final token.  
            e.g. {"1", "2" : Counter("3" : 1, "4" : 1)} returns: {"1", "2" : {"3" : 0.5, "4" : 0.5}}.  
        """
        # new dict to return
        ngram_probabilities = {}

        for n_min_1_grams in ngram_counts:
            counter = ngram_counts[n_min_1_grams]
            # total is used to calculate the probability
            total = ngram_counts[n_min_1_grams].total()
            # new dict to set probabilities for each possible final token
            token_prob = {}
            for token_count in counter.items():
                token = token_count[0]
                count = token_count[1]
                probability = count / total
                token_prob[token] = probability
            # for each n-1gram, set the calculated probability of each possible final token
            ngram_probabilities[n_min_1_grams] = token_prob

        return ngram_probabilities
            

if __name__ == "__main__":
    ngrammer = Ngrammer()

    #tokens = ngrammer.read_tok_file("test_files/kanker_wikipedia.tok")
    tokens = ngrammer.read_tok_file("test_files/test.tok")

    ngram_counts = ngrammer.get_ngram_counts(tokens, 3)
    ngram_probabilities = ngrammer.get_ngram_probabilities(ngram_counts)

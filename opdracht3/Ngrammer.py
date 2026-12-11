"""
An n-gram language model which can generate a new *.tok file from a *.tok file.
"""
import random
from collections import Counter


class Ngrammer():
    """
    An n-gram language model wich takes a *.tok file, and can be trained 
    for a user-specified value of *n* by cataloging which *n-1* tokens are followed 
    by which final tokens, and with what probability. 
    Then, starting from an arbitrary beginning, this model can successively draw new 
    tokens based on the calculated probabilities.
    These generated tokens can be written to a new *.tok file.
    """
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
        For each n-gram, get the counts of which final tokens follow which n-1 tokens.

        Parameters
        ----------
        tokens: list[str]
            List of tokens, as a list of strings.
        
        n: int
            Amount of tokens to use in the ngram (e.g. n=2 bigram, n=3 trigram)
        
        Returns
        -------
        ngram_counts: dict[tuple[str] : Counter[str:int]]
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


    def get_ngram_probabilities(self, tokens: list[str], n: int) -> dict[tuple[str] : dict[str:float]]:
        """
        For each n-gram, calculate the probabilities of which final tokens follow which n-1 tokens.

        Parameters
        ----------
        tokens: list[str]
            List of tokens, as a list of strings.
        
        n: int
            Amount of tokens to use in the ngram (e.g. n=2 bigram, n=3 trigram)
        
        Returns
        -------
        ngram_probabilities: dict[tuple[str] : dict[str:float]]  
            For each n-1 tokens, a dict holds the probabilty for each possible final token.  
            e.g. {"1", "2" : Counter("3" : 1, "4" : 1)} returns: {"1", "2" : {"3" : 0.5, "4" : 0.5}}.  
        """
        # get the counts
        ngram_counts = self.get_ngram_counts(tokens, n)

        # new dict to return (stores the converted counts to probabilities)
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


    def suggest_next_token(self, generated_tokens: list[str], n: int, ngrams_probs_dict: dict[int:dict[str:float]]) -> str:
        """
        Suggest a next token from a list of tokens.

        Parameters
        ----------
        generated_tokens: list[str]
            List of tokens to use. The last n-1 amount of tokens are used for suggesting the new token.
        
        n: int
            Amount of tokens to use in the ngram (e.g. n=2 bigram, n=3 trigram)  
        
        ngrams_probs_dict: dict[int:dict[str:float]]  
            Stores different ngrams: {n : {ngram_probabilites}}  
            e.g. {3 : trigram_probabilities, 2 : bigram_probabilities}  
        
        Returns
        -------
        next_token: str
            The suggested token
        """
        # get last n-1 amount of tokens, used to try suggest a next token
        slice_idx = len(generated_tokens) - (n-1)
        last_tokens = tuple(generated_tokens[slice_idx:])

        # if there are possible tokens to suggest, suggest a one.
        next_possible_tokens = ngrams_probs_dict[n].get(last_tokens)
        if next_possible_tokens:
            possible_tokens = list(next_possible_tokens.keys())
            probabilites = list(next_possible_tokens.values())
            # get a random token from the possible tokens, using the probabilities as weights
            next_token = random.choices(possible_tokens, weights=probabilites)[0]
            return next_token

        # backoff method
        # if no token could be suggested, use a lesser n-gram (e.g. bigram instead of trigram) to try next loop.
        else:
            # n can not be less than 2 (bigram is minimum)
            if n-1 < 2:
                return None
            # only create the lesser n-gram if it doesnt already exist
            if not ngrams_probs_dict.get(n-1):
                ngrams_probs_dict[n-1] = self.get_ngram_probabilities(generated_tokens, n-1)
            # try again with the lesser n-gram
            return self.suggest_next_token(generated_tokens, n-1, ngrams_probs_dict)


    def get_starting_point(self, n: int, ngrams_probs_dict: dict[int:dict[str:float]]):
        """
        Get a random starting point from dict of ngrams.

        Parameters
        ----------
        n: int
            Amount of tokens to use in the ngram (e.g. n=2 bigram, n=3 trigram)  
        
        ngrams_probs_dict: dict[int:dict[str:float]]  
            Stores different ngrams: {n : {ngram_probabilites}}  
            e.g. {3 : trigram_probabilities, 2 : bigram_probabilities} 
        
        Returns
        -------
        starting_point: list[str]
            List of starting tokens
        """
        # get a random starting points from ngram_probabilites
        possible_starting_points = list(ngrams_probs_dict[n].keys())
        starting_point = random.choice(possible_starting_points)

        return list(starting_point)


    def generate_tokens(self, tokens: list[str], n: int, max_tokens = 100) -> list[str]:
        """
        Generate *max_tokens* amount of tokens based on a list of tokens.  
        Uses calculated probabilities from ngram based on the list of tokens.  
        Uses "backoff" method for rare ngrams. See: https://www.geeksforgeeks.org/nlp/katzs-back-off-model-in-language-modeling/  
        Starting points is a random ngram.  

        Parameters
        ----------
        tokens: list[str]
            List of tokens, as a list of strings.
        
        n: int
            Amount of tokens to use in the ngram (e.g. n=2 bigram, n=3 trigram)

        max_tokens: int
            Amount of tokens to generate.
        
        Returns
        -------
        generated_tokens: list[str]
            List of generated tokens.
        """
        # n can not be larger than the list of tokens
        if n > len(tokens):
            raise Exception("n can not be larger than the amount of tokens in the *.tok file. \n" +
                            "Try a smaller n or a *.tok file with more tokens.")

        # stores different ngrams: {n : {ngram_probabilites}}
        # e.g. {3 : trigram_probabilities, 2 : bigram_probabilities}
        ngrams_probs_dict = {}
        ngrams_probs_dict[n] = self.get_ngram_probabilities(tokens, n)

        # create list to return from the starting point
        generated_tokens = self.get_starting_point(n, ngrams_probs_dict)

        # set a max amount of failed suggestions as a fail safe (if no tokens can be generated, it could create an infinite loop)
        # failed_suggestion_counter is reset each time a token is added.
        max_failed_suggestions = 100
        failed_suggestions_counter = 0
        faulty_token = None
        # generate tokens until the desired amount of tokens is reached
        while len(generated_tokens) < max_tokens and failed_suggestions_counter <= max_failed_suggestions:
            # returns None if it is not possible to suggest a token
            next_token = self.suggest_next_token(generated_tokens, n, ngrams_probs_dict)

            # if it was not possible to suggest a token OR if the next token was a previous faulty token,
            # remove the last added token and try again.
            if not next_token or next_token == faulty_token:
                failed_suggestions_counter += 1
                # only remove if there is anything to remove
                if len(generated_tokens) > 0:
                    faulty_token = generated_tokens.pop()
                # set new starting point if all tokens were removed
                else:
                    faulty_token = next_token
                    generated_tokens = self.get_starting_point(n, ngrams_probs_dict)
            # if it was possible to suggest a valid token, append it to the list
            else:
                failed_suggestions_counter = 0
                generated_tokens.append(next_token)

        # if it was not possible to generated the max amount of tokens, raise an error
        if failed_suggestions_counter > max_failed_suggestions:
            raise Exception("Could not generate desired amount of tokens. \n" +
                            f"Amount generated: {len(generated_tokens)}, amount desired: {max_tokens} \n" +
                            "Maybe try a different *.tok file with more tokens, or try a smaller max_tokens.")

        return generated_tokens


    def write_generated_tok_file(self, generated_tokens: list[str], filepath: str) -> None:
        """
        Write a list of generated tokens to a file.  
        Every 30 tokens an enter is written.  

        Parameters
        ----------
        generated_tokens: list[str]
            List of the generated tokens.
        
        filepath: str
            Path to the *.tok file to write.
        """
        with open(mode = "w", file = filepath, encoding = "utf-8") as file:
            step = 30
            for i in range(0, len(generated_tokens), step):
                tokens_list = generated_tokens[i : i+step]
                tokens_string = ",".join(tokens_list)
                file.write(tokens_string)
                file.write("\n")

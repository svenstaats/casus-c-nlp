"""
TODO
"""

import re
import math
import random
from collections import Counter
from typing import Generator

from sklearn.neural_network import MLPClassifier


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


    def tokenize_document(self, document, tokens):
        """
        Tokenize a document based on a list of tokens by applying the existing byte-pair encoding.

        Parameters
        ----------
        document: string, the document to tokenize
        tokens: list[string], list of tokens from the vocabulary

        Returns
        -------
        list[string], the document represented as a list of tokens.
        """
        # Convert the document to lowercase and split into individual characters
        splits = list(document.lower())
    
        # Combine neighbouring elements that match a token in the vocabulary
        for token in tokens:
            if len(token) > 1:
                splits = self.update_splits(splits, token)
    
        return splits

class BagOfWords():
    """
    Generate Bag-of-Words representations of documents using multi-hot, frequency and TF-IDF encoding.
    """

    def __init__(self):
        """
        Initialize the BagOfWords object with a Tokenizer object.
        """
        self.tokenizer = Tokenizer()

    def create_vocabulary(self, files, max_tokens = 1000):
        """
        Create a shared vocabulary from one or more text files using byte-pair encoding.

        Parameters
        ----------
        files: list[string], paths to the input text files
        max_tokens: integer, maximum number of tokens in the vocabulary, default is 1000

        Returns
        -------
        List[string]: list of tokens in the shared vocabulary
        """
        documents = []

        # Collect documents from all input files
        for file in files:
            documents.extend(self.tokenizer.read_text_file(file))

        # Create a shared vocabulary using byte-pair encoding
        tokens = self.tokenizer.bpe(documents, max_tokens = max_tokens)

        return tokens

    
    def multi_hot_encoding(self, document, tokens):
        """
        Generate a multi-hot encoding of a document based on the presence of tokens from the vocabulary.

        Parameters
        ----------
        document: string, the document to encode
        tokens: list[string], list of tokens from the vocabulary

        Returns
        -------
        list[integer], a list of numbers where 1 indicates that a token is present and 0 indicates that a token is not present. 
        """
        splits = self.tokenizer.tokenize_document(document, tokens)

        # Check whether each token from the vocabulary occurs in the document
        encoding = [1 if token in splits else 0 for token in tokens]

        return encoding

    
    def frequency_encoding(self, document, tokens):
        """
        Generate a frequency encoding of a document based on the number of occurrences of each token.

        Parameters
        ----------
        document: string, the document to encode
        tokens: list[string], list of tokens from the vocabulary

        Returns
        -------
        list[integer], number of occurrences of each token from the vocabulary in the document
        """
        splits = self.tokenizer.tokenize_document(document, tokens)

        # Count the occurrences of each token in the document
        counter = Counter(splits)

        # Store the frequencies in the same order as the vocabulary
        encoding = [counter[token] for token in tokens]

        return encoding

    def token_frequency(self, document, tokens):
        """
        Calculate the relative frequency of each vocabulary token in a document

        Parameters
        ----------
        document: string, the document to encode
        tokens: list[string], list of tokens from the vocabulary

        Returns
        -------
        list[float], relative frequencies of the tokens in the document
                     returns a list of zeroes if no vocabulary tokens are present
        """
        frequencies = self.frequency_encoding(document, tokens)

        total_tokens = sum(frequencies)

        # Prevent division by zero
        if total_tokens == 0:
            return [0] * len(tokens)

        # Divide each token frequency by the total number of counted tokens
        token_frequencies = [freq / total_tokens for freq in frequencies]

        return token_frequencies
    

    def inverse_document_frequency(self, documents, tokens):
        """
        Calculate the inverse document frequency (IDF) of each token based on all documents in the corpus.

        Parameters
        ----------
        documents: list[string], list of all documents in the corpus
        tokens: list[string], list of tokens from the vocabulary

        Returns
        -------
        list[float], IDF values for each token in the vocabulary
        """

        total_documents = len(documents)
        
        document_frequencies = Counter()

        # Count the number of documents in which each token is present
        for document in documents:

            # Use a set to count each token only once per document
            splits = set(self.tokenizer.tokenize_document(document, tokens))
            document_frequencies.update(splits)

        # Calculate IDF values using smoothing to prevent division by zero
        idf = [math.log((total_documents + 1) / (document_frequencies[token] + 1)) for token in tokens]

        return idf

    def tf_idf_encoding(self, document, tokens, idf):
        """
        Generate a TF-IDF encoding of a document by combining token frequency and inverse document frequency

        Parameters
        ----------
        document: string, the document to encode
        tokens: list[string], list of tokens from the vocabulary
        idf: list[float], previously calculated IDF values for the vocabulary

        Returns
        -------
        list[float], TF-IDF values for each token in the vocabulary
        """
        tf = self.token_frequency(document, tokens)

        # Multiply each token frequency by its corresponding IDF value
        tf_idf = [tf_value * idf_value for tf_value, idf_value in zip(tf, idf)]

        return tf_idf

    def write_bow_file(self, txt_file, bow_file, tokens, encoding_type, idf = None):
        """
        Encode each document from a text file using the selected encoding type and save the results in a .bow file.

        Parameters
        ----------
        txt_file: string, path to the input text file
        bow_file: string, path to the output .bow file
        tokens: list[string], list of tokens from the vocabulary
        encoding_type: string, encoding type to use: multi-hot, frequency or tf-idf
        idf: list[float] or None, IDF values required for TF-IDF encoding. Default is None

        Raises
        ------
        ValueError: if the encoding type is invalid or if TF-IDF encoding is selected without providing IDF values
        """
        # Validate the selected encoding type
        if encoding_type not in ['multi-hot', 'frequency', 'tf-idf']:
            raise ValueError("Invalid encoding type. Choose from 'multi-hot', 'frequency', or 'tf-idf'.")

        # Check if IDF values are provided for TF-IDF encoding
        if encoding_type == 'tf-idf' and idf is None:
            raise ValueError("IDF values must be provided for tf-idf encoding.")
        
        with open(bow_file, 'w', encoding='utf-8') as file:
            documents = self.tokenizer.read_text_file(txt_file)

            # Encode each document using the selected encoding type
            for document in documents:
                if encoding_type == 'multi-hot':
                    encoding = self.multi_hot_encoding(document, tokens)

                elif encoding_type == 'frequency':
                    encoding = self.frequency_encoding(document, tokens)

                elif encoding_type == 'tf-idf':

                    encoding = self.tf_idf_encoding(document, tokens, idf)

                # Write each encoded document as a single comma-separated line
                file.write(",".join(str(value) for value in encoding) + "\n")

    def process_files(self, files, encoding_type, max_tokens = 1000, tokens = None):
        """
        Process one or more text files using a shared vocabulary and generate a separate .bow file for each input file.

        Parameters
        ----------
        files: list[string], paths to the input text files
        encoding_type: string, encoding type to use: multi-hot, frequency or tf-idf
        max_tokens: integer, maximum number of tokens when creating a new vocabulary, default is 1000
        tokens: list[string] or None, tokens from an existing vocabulary, if None, a new vocabulary is created. Default is None.
        """
        # Create a new vocabulary or reuse an existing vocabulary
        if tokens is None:
            print("Creating vocabulary...", flush=True)
            tokens = self.create_vocabulary(files, max_tokens)
            print(f"Vocabulary created with {len(tokens)} tokens.", flush=True)
        else: 
            print(f"Reusing vocabulary with {len(tokens)} tokens.", flush=True)

        # Save the shared vocabulary in an .enc file
        enc_file = files[0].rsplit(".", 1)[0] + "_" + encoding_type + ".enc"
        self.save_vocabulary(tokens, enc_file)

        idf = None

        # Calculate the IDF values across all documents if TF-IDF is selected
        if encoding_type == 'tf-idf':
            documents = []

            for file in files:
                documents.extend(self.tokenizer.read_text_file(file))

            print("Calculating IDF values...", flush=True)
            idf = self.inverse_document_frequency(documents, tokens)
            print("IDF values calculated.", flush=True)

        # Generate a separate .bow file for each input file
        for file in files:
            bow_file = file.rsplit('.', 1)[0] + "_" + encoding_type + ".bow"

            print(f"Encoding {file}...", flush=True)
            self.write_bow_file(file, bow_file, tokens, encoding_type, idf)
            print(f"Encoded {file} to {bow_file}.", flush=True)

    def save_vocabulary(self, tokens, enc_file):
        """
        Save the vocabulary and corresponding token indices in a tab-separated .enc file

        Parameters
        ----------
        tokens: list[string], list of tokens from the vocabulary
        enc_file: string, path to the output .enc file
        """
        with open(enc_file, 'w', encoding='utf-8') as file:

            # Write each token with its corresponding index
            for i, token in enumerate(tokens):
                file.write(f'{i}\t"{token}"\n')


class Embedding():
    """
    Generate token embeddings using Continuous Bag-of-Words (CBOW)
    """

    def __init__(self):
        """
        Initialize Tokenizer to reuse existing tokenization methods.
        """
        self.tokenizer = Tokenizer()

    def read_tok_file(self, tok_file):
        """
        Read a .tok file and convert the token indices to integers

        Parameters
        ----------
        tok_file: string, path to the input .tok file

        Returns
        -------
        list[list[integer]], list of documents where each document is represented as a list of token indices
        """

        documents = []

        with open(tok_file, 'r', encoding='utf-8') as file:
            for line in file:
                line = line.strip()

                # Skip empty lines
                if not line:
                    continue

                # Split the line and convert the token indices to integers
                tokens = [int(token) for token in line.split(',')]

                # Store each document as a separate list
                documents.append(tokens)

            return documents

    def create_context_windows(self, documents, n):
        """
        Create context windows and corresponding target tokens for CBOW

        Parameters
        ----------
        documents: list[list[integer]], list of documents containing token indices
        n: integer, number of context tokens on each side of the target token

        Returns
        -------
        list[tuple[list[integer], integer]], list of context windows and their corresponding target tokens.
        """
        windows = []

        for document in documents:

            # Only use tokens with a complete context window
            for i in range(n, len(document) - n):

                # Select n tokens to the left and right of the target token
                left_context = document[i - n : i]
                right_context = document[i + 1 : i + n + 1]

                # Add the left and right context
                context = left_context + right_context
                target = document[i]

                # Add context and target token to the list windows
                windows.append((context, target))

        return windows

    def multi_hot_encoding_cbow(self, context, vocabulary_size):
        """
        Generate a multi-hot encoding of the context tokens
        
        Parameters
        ----------
        context: list[integer], list of token indices in the context
        vocabulary_size: integer, number of tokens in the vocabulary

        Returns
        -------
        list[integer], multi-hot encoding of the context
        """
        # Initialize the encoding with zeroes
        encoding = [0] * vocabulary_size

        # Set the value to 1 for each token present in the context
        for token in context:
            encoding[token] = 1

        return encoding

    def create_training_data(self, documents, n, vocabulary_size):
        """
        Create input data and target labels for training the CBOW model
        
        Parameters
        ----------
        documents: list[list[integer]], list of documents containing token indices
        n: integer, number of context tokens on each side of the target token
        vocabulary_size: integer, number of tokens in the vocabulary

        Returns
        -------
        tuple[list[list[integer]], list[integer]], multi-hot encoded contexts and corresponding target tokens
        """
        windows = self.create_context_windows(documents, n)

        x = []
        y = []

        for context, target in windows:

            # Convert the context to a multi-hot encoding
            encoding = self.multi_hot_encoding_cbow(context, vocabulary_size)

            # Store the encoded context and corresponding target token
            x.append(encoding)
            y.append(target)

        return x, y

    def train_model(self, x, y, hidden_neurons): 
        """
        Train a CBOW model using a neural network with one hidden layer

        Parameters
        ----------
        x: list[list[integer]], multi-hot encoded contexts
        y: list[integer], corresponding target tokens
        hidden_neurons: integer, number of neurons in the hidden layer

        Returns
        -------
        MLPClassifier, trained CBOW model
        """
        # Initialize the classifier with one hidden layer
        model = MLPClassifier(
            hidden_layer_sizes=(hidden_neurons,),
            random_state=42
        )

        # Train the classifier using the contexts and target tokens
        model.fit(x, y)

        return model

    def get_embedding(self, model):
        """
        Extract the embedding vectors from the trained CBOW model

        Parameters
        ----------
        model: MLPClassifier, trained CBOW model

        Returns
        -------
        dict[integer, list[float]], token indices and their corresponding embedding vectors
        """
        embeddings = {}

        # Retrieve the weights between the hidden and output layer
        weights = model.coefs_[1]

        if len(model.classes_) <3:
            raise ValueError("At least three target classes are required")

        # Retrieve the embedding vector for each target token
        for i, token in enumerate(model.classes_):
            embeddings[int(token)] = weights[:, i].tolist()

        return embeddings

    def save_embeddings(self, embeddings, emb_file):
        """
        Save the token indices and corresponding embedding vectors in a .emb file
        
        Parameters
        ----------
        embeddings: dict[integer, list[float]], token indices and their corresponding embedding vectors
        emb_file: string, path to the output .emb file
        """
        with open(emb_file, 'w', encoding='utf-8') as file:
            
            for token, vector in embeddings.items():

                # Convert the embedding values to comma-separated strings
                values = ",".join(str(value) for value in vector)

                # Write the token index and corresponding embedding vector
                file.write(f"{token}\t{values}\n")

    def process_file_cbow(self, tok_file, enc_file, n, hidden_neurons):
        """
        Process a .tok file, train a CBOW model and save the embeddings in a .emb file

        Parameters
        ----------
        tok_file: string, path to the input .tok file
        enc_file: string, path to the corresponding vocabulary file
        n: integer, number of context tokens on each side of the target token
        hidden_neurons: integer, number of neurons in the hidden layer
        """
        # Read the vocabulary and determine its size
        tokens = [token for index, token in self.tokenizer.read_enc_file(enc_file)]
        vocabulary_size = len(tokens)

        # Read the tokenized documents
        documents = self.read_tok_file(tok_file)

        # Create the training data
        print("Creating training data...", flush=True)
        x, y = self.create_training_data(documents, n, vocabulary_size)

        # Train the CBOW model
        print("Training CBOW model...", flush=True)
        model = self.train_model(x, y, hidden_neurons)

        # Extract the embedding vectors
        embeddings = self.get_embedding(model)

        # Create the output filename and save the embeddings
        emb_file = tok_file.rsplit('.', 1)[0] + f"_n{n}_h{hidden_neurons}.emb"
        self.save_embeddings(embeddings, emb_file)

        print(f"Embeddings saved to {emb_file}.", flush=True)


class Ngrammer():
    """
    An n-gram language model wich trains on a *.tok file, with a user-specified 
    value of *n*, by cataloging which *n-1* tokens are followed by which final tokens,
    and with what probability. 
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
                if line_tokens != [""]:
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
            Unigrams use 1 empty tuple as key (they have no n-1 tokens). 
        """
        ngram_counts = {}
        for idx in range(len(tokens) - (n-1)):
            # split ngram, e.g. n-gram n=3: ["1", "2", "3"] splits into ("1", "2") and "3".
            # convert list to tuple (list not allowed as dict key)
            # unigrams only have 1 empty tuple as key!! (they have no n-1 tokens)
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
            Unigrams use 1 empty tuple as key (they have no n-1 tokens). 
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
        # n can not be equal to or smaller than zero
        elif n <= 0:
            raise Exception("n can not be equal to or smaller than zero. Try an n equal to 1 or bigger.")

        # stores different ngrams: {n : {ngram_probabilites}}
        # e.g. {3 : trigram_probabilities, 2 : bigram_probabilities}
        ngrams_probs_dict = {}
        # lesser ngrams are used for backoff method
        for i in range(1, n+1):
            ngrams_probs_dict[i] = self.get_ngram_probabilities(tokens, i)

        # create list to return from the starting point
        generated_tokens = self.get_starting_point(n, ngrams_probs_dict)

        # generate tokens until the desired amount of tokens is reached
        while len(generated_tokens) < max_tokens:
            # returns None if it is not possible to suggest a token
            next_token = self.suggest_next_token(generated_tokens, n, ngrams_probs_dict)

            # if it was not possible to suggest a token, raise an error.
            if next_token is None:
                raise Exception("Could not suggest any tokens. The *.tok file may be empty or invalid.")
            # if it was possible to suggest a valid token, append it to the list
            else:
                generated_tokens.append(next_token)

        return generated_tokens


    def get_starting_point(self, n: int, ngrams_probs_dict: dict[int:dict[tuple[str]:dict[str:float]]]):
        """
        Get a random starting point from dict of ngrams.

        Parameters
        ----------
        n: int
            Amount of tokens to use in the ngram (e.g. n=2 bigram, n=3 trigram)  
        
        ngrams_probs_dict: dict[int:dict[tuple[str]:dict[str:float]]]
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


    def suggest_next_token(self, generated_tokens: list[str], n: int, ngrams_probs_dict: dict[int:dict[tuple[str]:dict[str:float]]]) -> str:
        """
        Suggest a next token from a list of tokens.

        Parameters
        ----------
        generated_tokens: list[str]
            List of tokens to use. The last n-1 amount of tokens are used for suggesting the new token.
        
        n: int
            Amount of tokens to use in the ngram (e.g. n=2 bigram, n=3 trigram)  
        
        ngrams_probs_dict: dict[int:dict[tuple[str]:dict[str:float]]]  
            Stores different ngrams: {n : {ngram_probabilites}}  
            e.g. {3 : trigram_probabilities, 2 : bigram_probabilities}  
        
        Returns
        -------
        next_token: str
            The suggested token
        """
        # get last n-1 amount of tokens, used to try suggest a next token
        if n > 1:
            last_tokens = tuple(generated_tokens[-(n-1):])
        # unigrams dont use other tokens to try to suggest a token
        else:
            last_tokens = ()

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
            # n can not be less than 1 (unigram is minimum)
            if n-1 <= 0:
                return None

            # try again with the lesser n-gram
            return self.suggest_next_token(generated_tokens, n-1, ngrams_probs_dict)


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

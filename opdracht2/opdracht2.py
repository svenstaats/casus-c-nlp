"""
Extract titles and abstracts from pickled PubMed XML dump files containing publications, 
classify the publications based on cancer-related keywords in their abstracts,
and create two balanced text datasets.
"""
import pickle
import random

# Keywords to identify cancer-related publications
cancer_keywords = [
    "cancer",
    "tumor",
    "carcinoma",
    "neoplasm",
    "tumour",
    "leukemia",
    "lymphoma",
    "leukaemia",
    "melanoma",
    "metastasis",
    "oncology",
]

# Load publications from the pickled PubMed XML dump with pickle
with open('/commons/data/NCBI/PubMed/pubmed21n1007.xml.dump', 'rb') as pickle_file:
    publications = pickle.load(pickle_file)['PubmedArticleSet']['PubmedArticle']
  
def get_text(index):
  """
  Extract the title and abstract of a PubMed publication and assign a class label based
  on the presence of cancer-related keywords in the abstract. The class label 1 means that
  the abstract contains a cancer-related keyword and 0 means that it does not.

  Parameters
  ----------
  Index: int, index of the publications list 

  Returns
  -------
  tuple[str, int] or None, the combined title and abstract as a string and the corresponding 
                           class label as an integer (1 or 0).
                           Returns None if the title or abstract is missing or empty.
  """
  
  # Retrieve the article from the publication
  publication = publications[index]['MedlineCitation']['Article']
  
  # Extract the title and convert to as string if stored as a dictionary
  title = publication['ArticleTitle']
  if isinstance(title, dict):
    title = title.get('#text', '')

  # Skip publications with a missing or empty title
  if not title or not title.strip():
    return None

  # Check if publication contains an abstract
  if 'Abstract' not in publication:
    return None

  # Check if the abstract contains an AbstractText key
  if 'AbstractText' not in publication['Abstract']:
    return None

  # Retrieve the abstract and extract the text if abstract is stored in a dictionary
  abstract = publication['Abstract']['AbstractText']
  if isinstance(abstract, dict):
    abstract = abstract.get('#text', '')

  # Combine abstract sections if stored as a list
  elif isinstance(abstract, list):
    parts = []

    for part in abstract:
      if isinstance(part, dict):
        parts.append(part.get('#text') or '')
      else:
        parts.append(part or '')

    abstract = ' '.join(parts)

  # Skip publications with a missing or empty abstract
  if not abstract or not abstract.strip():
    return None

  # Assign a class label based on cancer-related keywords
  if any(keyword in abstract.lower() for keyword in cancer_keywords):
    label = 1
  else:
    label = 0 
  return title + ' ' + abstract, label

# Initialize lists for both classes
cancer = []
non_cancer = []

# Process and group publications based on their class labels
for i in range(len(publications)):
  result = get_text(i)

  # Skip invalid publications
  if result is None:
    continue

  # Normalize whitespace to store each publication on a single line
  text, label = result
  text = ' '.join(text.split())

  # Save the assigned publications in the correct list
  if label == 1:
    cancer.append(text)
  else:
    non_cancer.append(text)

# Limit both classes to an equal number of publications, 500 is adjustable to your preference
size = min(len(cancer), len(non_cancer), 500)

# Set a fixed random seed for reproducibility
random.seed(42)

# Randomly sample publications to create a balanced dataset
cancer = random.sample(cancer, size)
non_cancer = random.sample(non_cancer, size)

# Save the assigned publications in separate files
with open('cancer.txt', 'w', encoding='utf-8') as cancer_file:
  for text in cancer:
    cancer_file.write(text + '\n')

with open('non_cancer.txt', 'w', encoding='utf-8') as non_cancer_file:
  for text in non_cancer:
    non_cancer_file.write(text + '\n')

# Check the class distribution
print('Cancer:', len(cancer))
print('Non-cancer:', len(non_cancer))
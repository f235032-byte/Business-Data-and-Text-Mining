# Data sources and provenance

Dataset: [MAiDE-up — MichiganNLP on Hugging Face](https://huggingface.co/datasets/MichiganNLP/MAiDE-up).

The project selected source 0 human-written hotel reviews in French and German and excluded source 1. The working subset initially contained 1,000 records per language. Seven rows were removed during cleaning (five exact normalized duplicates and two reviews shorter than three normalized words), leaving 1,993 reviews: 997 French and 996 German.

The dataset publisher lists an MIT licence, but the underlying review rights and original collection period have not been independently verified. No review date field was available in the supplied data. Obtain the dataset from its publisher and check applicable terms before use or redistribution.

Sentiment labels are derived from ratings: below 5 = Negative; 5 to below 7 = Neutral; 7 and above = Positive. These are rating proxies, not human annotations of textual sentiment.

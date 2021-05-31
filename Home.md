# Overview
    Most of this project was done within a single Jupyter notebook. All of the work was done within a pipenv virtual environment, but the dependencies are exported to requirements.txt. 

## Data Loading/Processing
    For the dataset within this project, it is assumed that the data is located within a root folder, and within that root folder, the innermost directory is the associated label/theme of documents within that directory. It is also assumed that all files would be in a plaintext format, so videos would need to be converted to transcripts, and pdfs/websites would have to be converted to plaintext using online tools. 
    After all files are loaded, they are tokenized using `gensim.utils.simple_preprocess`. Then, stopwords are removed according to `gensim.parsing.preprocessing.STOPWORDS`, and all of the tokens are then stemmed using `WordNetLemmatizer`.  

## LDA Model Construction
    In this project, Latent Dirichlet Allocation was utilized to identify topics within the documents. The LDA model is trained using the dictionary and bag of words corpus. Although tf-idf was explored, it empirically performed far worse, as it caused one theme to contain all of the topics, and rest to be insignificant. Training the LDA model without tf-idf performed much better and resulted in more distinct topics, when the topics are visualized using PCA (pyLDAvis). It is important that the topics of the LDA model are not confused with labels/themes of documents, as the latent topics will not necessarily correlate directly with predefined document labels. 

## Visualizations
    Several visualizations exist to analyze what is actually represented in the data and LDA model. The first one visualizes each topic as a wordcloud. The second cell uses the pyLDAvis library to visualize each topic. The third graphs the distribution of document lengths. The fourth graphs each topic’s word weights and respective frequency in the entire corpus. 
Topic Relation Discovery
Hugo also advised that I try to discover relationships among the topics for each theme. To represent this, for each theme/label, the covariance matrix of all associated documents was computed, resulting in a `(num_topics x num_topics)` matrix for each label. A positive covariance would mean both of the topics tended to positively correlate with each other, whereas a negative covariance two topics negatively correlated with each other. 
    Once each theme has its own respective covariance matrix, the cosine-similarity was computed between each theme’s covariance matrix, creating a `(num_themes) x (num_themes)` distance matrix. Although there may be more robust methods of computing similarity between topic distributions for various themes, with our limited time, this seemed like a logical approach and tended to produce favorable results. 
    With a distance matrix, a dendrogram is also created, using hierarchical clustering, to cluster labels that tend to have similar topic distributions. 

## Topic Classification
    An important aspect of Hexis is to automatically label and annotate documents. Due to our limited time and dataset, we simply assumed that each document will only have one label keyword, even though in reality it could have multiple. 
Several machine learning methods were utilized in order to perform classification. For each experiment, a 30-70 train/test split was utilized, and classification was performed on un-normalized data (raw probability vectors). The algorithms that were explored were **K-nearest-neighbors, Support Vector Machines, Decision Trees, and Naive Bayes Classifiers**. 
If multi-label classification needed to be performed, a MLP or Artificial Neural Network with logistical outputs could be utilized. Additionally, some RNN or LSTM could also be utilized, using the processed documents as input rather than topic distributions from the LDA model. 

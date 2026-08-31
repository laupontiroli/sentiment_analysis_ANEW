import numpy as np

vocab = pipeline.named_steps['tfidf'].vocabulary_
clf = pipeline.named_steps['clf']

feature_names = np.array(pipeline.named_steps['tfidf'].get_feature_names_out())
probabilities = pipeline.predict_proba(feature_names)

proba_df = pd.DataFrame(probabilities, index=feature_names, columns=clf.classes_)
proba_df.rename(columns={1: 'positive', 0: 'negative'}, inplace=True)
proba_df = proba_df.sort_values(by='positive', ascending=False)
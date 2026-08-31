from sklearn.metrics import classification_report

# Treino
pipeline.fit(train_df['text'], train_df['label'])

# Predição e avaliação
y_pred = pipeline.predict(test_df['text'])
report = classification_report(test_df['label'], y_pred)
print(report)
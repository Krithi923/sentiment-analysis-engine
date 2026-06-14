import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn import metrics


df=pd.read_csv("sentiment_dataset_1000.csv")
df=df[df.label != 'neutral']
df['label']=df['label'].map({'positive':1,'negative':0})
df

X_train,X_test,y_train,y_test=train_test_split(df['text'],df['label'],test_size=0.15,random_state=42)

model=make_pipeline(CountVectorizer(ngram_range=(1,2)),MultinomialNB())

model.fit(X_train,y_train)

predictions=model.predict(X_test)
accuracy=metrics.accuracy_score(y_test,predictions)

print(f"AI Accuracy Score: {accuracy*100:.2f}%\n")

print("\n--- 🤖 The Sentiment Bot is LIVE! ---")
print("Type a sentence to test it, or type 'exit' to stop.")

while True:
    # 1. Get input from the user
    user_input = input("\nEnter a review: ")

    # 2. Check if the user wants to quit
    if user_input.lower() in ['exit', 'quit']:
        print("Goodbye! 👋")
        break

    # 3. Predict (The model expects a list, so we put [user_input])
    prediction = model.predict([user_input])
    
    # 4. Show the result
    if prediction[0] == 1:
        print("🤖 AI Decision: POSITIVE 👍")
    else:
        print("🤖 AI Decision: NEGATIVE 👎")
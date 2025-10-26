import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, hinge_loss, confusion_matrix

df = pd.read_csv('fake_news.csv')
print(df.head())

print(df.describe())

df = df.drop(columns = ['Unnamed: 0','title'])
df.head()


df_label = df.label.value_counts()
df_label.columns = ['count', 'label']
df_label = df_label.reset_index()
df_label.head()
plt.figure(figsize=(10,5))
sns.barplot(df_label, x ='label', y ='count')
plt.title('Количество фейковых и раельных новостей')
plt.xlabel('Фейковые или реальные новости')
plt.ylabel('Количество новостей')
plt.show()


X_train,X_test,y_train,y_test = train_test_split(df['text'], df.label, test_size = 0.2, random_state=7)
x_train, x_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.3, random_state=7 )

tfid = TfidfVectorizer(stop_words = 'english', max_df=0.75)
tfid_train = tfid.fit_transform(x_train)
tfid_val = tfid.transform(x_val)
tfid_test = tfid.transform(X_test)

model = PassiveAggressiveClassifier(max_iter=50, verbose=True)
model.fit(tfid_train,y_train)

y_train_pred = model.predict(tfid_train)
loss_train = hinge_loss(y_train, model.decision_function(tfid_train))
print(f"Потери на обучающей выборке составили{loss_train:.2f}")

train_accuracy = model.score(tfid_train,y_train)
print(f"Точность на обучающей выборке{train_accuracy:.3f}")

y_pred_val = model.predict(tfid_val)

val_accuracy = accuracy_score(y_val, y_pred_val)
print(f"Точность на валидационной выборке {val_accuracy:.2f}")

y_pred = model.predict(tfid_test)

batch_acc = accuracy_score(y_test,y_pred)
print(f"Точность на тестовой выборке{batch_acc:.3f}")

loss_test = hinge_loss(y_test, model.decision_function(tfid_test))
print(f"Потери на тестовой выборке составили {loss_test:.2f}")

matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8,4))
sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
plt.xlabel('Предскание модели')
plt.ylabel('Истинное значение')
plt.title('Матрица ошибок(Confusion matrix)')
plt.show()
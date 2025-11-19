import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

#Load and concatenate initial CSV files
folder_path = "kaggle/input/network-malware-detection-connection-analysis"
csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]

df_list = []
for file in csv_files:
    df = pd.read_csv(os.path.join(folder_path, file), sep='|', low_memory=False)
    df_list.append(df)

data = pd.concat(df_list, ignore_index=True)

#Drop unnecessary columns + rows with no values
drop_cols = ['uid', 'history', 'tunnel_parents', 'detailed-label', 'local_resp', 'local_orig', 'missed_bytes']
data.drop(columns=drop_cols, inplace=True, errors='ignore')
data.dropna(subset=['label', 'proto', 'service', 'duration', 'orig_bytes', 'resp_bytes'], inplace=True)

#Remove string entries in numeric columns
for col in ['duration', 'orig_bytes', 'resp_bytes']:
    data[col] = data[col].replace('-', np.nan)
    data[col] = pd.to_numeric(data[col], errors='coerce')
    data[col].fillna(0, inplace=True)

#Encode category columns
data['proto'] = data['proto'].astype('category').cat.codes
data['service'] = data['service'].astype('category').cat.codes

#Convert Malicious/Benign labels to binary
data['label'] = data['label'].apply(lambda x: 0 if x == 'Benign' else 1)

#Select features and labels
features = ['proto', 'service', 'duration', 'orig_bytes', 'resp_bytes']
X = data[features]
y = data['label']

#Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

#Train the Random Forest model
clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)

#Display evaluation
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

#Display a boxplot of labels
sns.countplot(x="label", data=df, order=df['label'].value_counts().index)
plt.xticks(rotation=90)
plt.title("Label Distributions")
plt.show()

# Display a histrogram of 95th percentile
df['duration'] = pd.to_numeric(df['duration'], errors='coerce')
df['duration'] = df['duration'].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=['duration'])
limit = df['duration'].quantile(0.95)
sns.histplot(df[df['duration'] <= limit]['duration'], bins=50, kde=True)
plt.title('Distribution of "Duration" at 95th percentile')
plt.show()

# Display a correlation matrix using a heatmap
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=False, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

# Display a confusion matrix using a heatmap
conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='PuRd', xticklabels=y.unique(), yticklabels=y.unique())
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix of Random Forest Results')
plt.show()

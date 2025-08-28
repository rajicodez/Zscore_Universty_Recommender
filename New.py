import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from flask import Flask, render_template, request

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.tree import plot_tree


# --- 1. Data Loading, Preprocessing, and Model Training ---
# This entire section runs only once when the Flask application starts,
# so the data and model are ready to be used for all requests.

try:
    df = pd.read_csv('university_dataset.csv')
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Error: 'university_dataset.csv' not found. Please ensure it's in the correct location.")
    exit()

# Data Cleaning
df['Stream'] = df['Stream'].str.strip().str.lower()
df['District'] = df['District'].str.strip().str.lower()
df['Degree Program'] = df['Degree Program'].str.strip().str.lower()

# Get unique values for dropdowns
unique_streams = sorted(df['Stream'].unique().tolist())
unique_districts = sorted(df['District'].unique().tolist())

# One-Hot Encoding
encoder_stream = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
encoded_streams = encoder_stream.fit_transform(df[['Stream']])
encoded_stream_df = pd.DataFrame(encoded_streams, columns=encoder_stream.get_feature_names_out(['Stream']))
encoded_stream_df.index = df.index

encoder_district = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
encoded_districts = encoder_district.fit_transform(df[['District']])
encoded_district_df = pd.DataFrame(encoded_districts, columns=encoder_district.get_feature_names_out(['District']))
encoded_district_df.index = df.index

# Create processed feature set
df_processed = pd.concat([df[['Min Z-score']], encoded_stream_df, encoded_district_df], axis=1)

# Create a mapping for program IDs
df['Program_ID'] = df['Degree Program'].astype('category').cat.codes
program_id_to_name = dict(enumerate(df['Degree Program'].astype('category').cat.categories))

# Define features (X) and target (y)
X = df_processed
y = df['Program_ID']

# Show class counts
class_counts = y.value_counts()
print("Class distribution (Program_ID):")
print(class_counts[class_counts < 5])  # Show classes with fewer than 5 samples

# Split data and train the model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Class distribution info
dt_classifier = DecisionTreeClassifier(random_state=42)
dt_classifier.fit(X_train, y_train)

# Predict on both train and test sets
y_train_pared = dt_classifier.predict(X_train)
y_test_pared = dt_classifier.predict(X_test)

# Calculate accuracy
train_acc = accuracy_score(y_train, y_train_pared)
test_acc = accuracy_score(y_test, y_test_pared)

# --- Plot Accuracy Comparison ---
# Create a DataFrame for plotting
acc_df = pd.DataFrame({
    'Set': ['Train', 'Test'],
    'Accuracy': [train_acc, test_acc]
})

# Plot with hue assigned
sns.barplot(data=acc_df, x='Set', y='Accuracy', hue='Set', palette='viridis', legend=False)
plt.ylim(0, 1)
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')
plt.tight_layout()
plt.savefig('accuracy_comparison.png')
plt.close()
print("Saved accuracy comparison plot as 'accuracy_comparison.png'")


plt.figure(figsize=(20, 10))
plot_tree(dt_classifier,
          feature_names=X.columns,
          class_names=list(program_id_to_name.values()),
          filled=True,
          rounded=True,
          fontsize=10)
plt.title("Decision Tree Structure")
plt.savefig("decision_tree_structure.png")
plt.close()

# Save the trained Decision Tree model
joblib.dump(dt_classifier, 'decision_tree_model.pkl')
print("Model saved as 'decision_tree_model.pkl'")


# --- 2. Recommendation Functions ---
def recommend_courses_ml_based(z_score, stream, district, ml_model, encoder_stream, encoder_district,
                               program_id_to_name, df_full_data, df_processed):
    stream = stream.strip().lower()
    district = district.strip().lower()

    # Create input vector (as before)
    all_encoded_cols = encoder_stream.get_feature_names_out(['Stream']).tolist() + \
                       encoder_district.get_feature_names_out(['District']).tolist()
    student_input_df = pd.DataFrame(0, index=[0], columns=all_encoded_cols)
    student_input_df['Min Z-score'] = z_score

    stream_col = f'Stream_{stream}'
    if stream_col in student_input_df.columns:
        student_input_df[stream_col] = 1

    district_col = f'District_{district}'
    if district_col in student_input_df.columns:
        student_input_df[district_col] = 1

    student_input_df = student_input_df.reindex(columns=df_processed.columns.tolist(), fill_value=0)

    # Predict program
    predicted_program_id = ml_model.predict(student_input_df)[0]
    predicted_program_name = program_id_to_name.get(predicted_program_id, "Unknown Program")

    # Ensure predicted program belongs to the selected stream
    programs_in_stream = df_full_data[df_full_data['Stream'] == stream]['Degree Program'].unique()

    if predicted_program_name not in programs_in_stream:
        # If not in stream, pick the best eligible program from the stream (by Z-score)
        eligible_programs = df_full_data[
            (df_full_data['Stream'] == stream) &
            (df_full_data['Min Z-score'] <= z_score)
            ].sort_values('Min Z-score', ascending=False)

        if not eligible_programs.empty:
            predicted_program_name = eligible_programs.iloc[0]['Degree Program']
        else:
            predicted_program_name = "No eligible program found in this stream"

    # Filter top 5 eligible courses from the same stream/district (excluding predicted program)
    eligible_courses = df_full_data[
        (df_full_data['Stream'] == stream) &
        (df_full_data['District'] == district) &
        (df_full_data['Min Z-score'] <= z_score)
        ][['Degree Program', 'Min Z-score']]

    top_5_courses = (
        eligible_courses[eligible_courses['Degree Program'] != predicted_program_name]
        .drop_duplicates(subset='Degree Program')
        .sort_values(by='Min Z-score', ascending=False)
        .head(5)
        .reset_index(drop=True)
    )

    return {
        'predicted_program': pd.DataFrame({'Recommended Program': [predicted_program_name]}),
        'top_5_courses': top_5_courses
    }


# --- 3. Flask Application Routes ---
app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        z_score = float(request.form['z_score'])
        stream = request.form['stream']
        district = request.form['district']

        results = recommend_courses_ml_based(
            z_score,
            stream,
            district,
            dt_classifier,
            encoder_stream,
            encoder_district,
            program_id_to_name,
            df,
            df_processed  # Make sure this is passed in!
        )
        print(results['predicted_program'])

        # Convert both DataFrames to HTML


        if not results['predicted_program'].empty:
            predicted_program_text = results['predicted_program'].iloc[0, 0]  # First row, first column
        else:
            predicted_program_text = None

        print(results['predicted_program'])

        if results['top_5_courses'].empty:
            top5_html = None
        else:
            top5_html = results['top_5_courses'].to_html(
                classes=['table-auto', 'w-full', 'text-left', 'bg-white', 'rounded-lg'],
                index=False
            )



        return render_template('index.html',
                               predicted_program_text=predicted_program_text,
                               top5_results=top5_html,
                               z_score=z_score,
                               stream=stream,
                               district=district,
                               unique_streams=unique_streams,
                               unique_districts=unique_districts)

    return render_template('index.html',
                           predicted_program_text=None,
                           top5_results=None,
                           unique_streams=unique_streams,
                           unique_districts=unique_districts)

if __name__ == '__main__':
    app.run(debug=True)

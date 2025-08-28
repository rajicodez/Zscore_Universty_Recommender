import os
import pandas as pd
import numpy as np
import re

# --- 1. Helper Functions ---

def clean_course_name(course_name):
    """Cleans and standardizes course names."""
    course_name = course_name.replace("*", "")
    course_name = re.sub(r"\[([^\]]+)\]", r"\1", course_name)
    course_name = course_name.replace("-", " ")
    course_name = re.sub(r"\s+", " ", course_name)
    return course_name.strip()

def classify_stream(course_name):
    """Classifies a course into one of the 4 education streams."""
    name = course_name.lower()

    if any(keyword in name for keyword in [
        "science", "chemistry", "physics", "biology", "mathematics",
        "bio", "zoology", "botany", "statistics", "engineering",
        "laboratory", "biomedical", "pharmacy", "dental", "medicine",
        "nursing", "radiography", "physiotherapy", "biochemistry",
        "geology", "environment", "optometry", "physiology", "medical imaging"
    ]):
        return "Science Stream"

    elif any(keyword in name for keyword in [
        "commerce", "accounting", "business", "banking", "management",
        "economics", "entrepreneurship", "finance", "marketing",
        "human resource", "project management", "real estate"
    ]):
        return "Commerce Stream"

    elif any(keyword in name for keyword in [
        "arts", "history", "geography", "language", "literature",
        "education", "social", "music", "dance", "drama", "theatre",
        "visual", "aesthetic", "translation", "philosophy", "yoga",
        "peace", "conflict", "islamic", "arabic", "sinhala", "tamil",
        "english", "teaching", "communication", "mass media"
    ]):
        return "Arts Stream"

    elif any(keyword in name for keyword in [
        "technology", "engineering technology", "biosystems", "information technology",
        "software", "computer", "ict", "it", "tech", "systems", "logistics",
        "quantity surveying", "fashion", "architecture", "urban", "green",
        "mineral", "transport", "mechatronics", "surveying", "automotive",
        "electronics"
    ]):
        return "Technology Stream"

    return "Unclassified"

# --- 2. Setup ---

data_folder = 'cutoff_files'  # Folder with raw district-wise Z-score CSVs
csv_files = [file for file in os.listdir(data_folder) if file.endswith('.csv')]

all_synthetic_rows = []
unique_courses = set()

# --- 3. Process Each File ---

for csv_file in csv_files:
    print(f"Processing: {csv_file}")
    file_path = os.path.join(data_folder, csv_file)

    df_raw = pd.read_csv(file_path, header=None, skiprows=1)

    course_names = df_raw.iloc[0]
    university_names = df_raw.iloc[1]

    columns = []
    for course, uni in zip(course_names, university_names):
        course_str = str(course).strip() if pd.notna(course) else ""
        uni_str = str(uni).strip() if pd.notna(uni) else ""

        if course_str == "":
            columns.append("district")
        else:
            combined = f"{course_str} ({uni_str})" if uni_str else course_str
            cleaned = clean_course_name(combined)
            columns.append(cleaned)
            unique_courses.add(cleaned)

    df_data = df_raw.iloc[3:].copy()
    df_data.columns = columns
    df_data.rename(columns={df_data.columns[0]: "district"}, inplace=True)
    df_data.replace("NQC", pd.NA, inplace=True)

    course_columns = df_data.columns.drop('district')
    for col in course_columns:
        df_data[col] = pd.to_numeric(df_data[col], errors='coerce')

    districts = df_data['district'].unique()

    for district in districts:
        # 🚀 Increased number of students per district to boost coverage
        students_per_district = np.random.randint(1000, 1500)

        cutoffs = df_data[df_data['district'] == district][course_columns].iloc[0]
        valid_courses = cutoffs.dropna()

        if valid_courses.empty:
            continue

        for _ in range(students_per_district):
            min_cutoff = valid_courses.min()
            max_cutoff = valid_courses.max()
            z_score = np.random.normal(loc=(min_cutoff + max_cutoff) / 2, scale=0.3)

            qualified_courses = valid_courses[valid_courses <= z_score]

            if qualified_courses.empty:
                assigned_course = "No Admission"
            else:
                assigned_course = clean_course_name(str(qualified_courses.idxmax()))

            stream = classify_stream(assigned_course)

            all_synthetic_rows.append({
                'district': district,
                'z_score': round(z_score, 3),
                'assigned_course': assigned_course,
                'stream': stream
            })

# --- 4. Final Dataset Assembly ---

synthetic_df = pd.DataFrame(all_synthetic_rows)

# Rename to match ML expectations
synthetic_df.rename(columns={
    'z_score': 'Min Z-score',
    'assigned_course': 'Degree Program',
    'district': 'District',
    'stream': 'Stream'
}, inplace=True)

# Reorder (optional)
synthetic_df = synthetic_df[['Min Z-score', 'Stream', 'District', 'Degree Program']]

# 🧹 Remove programs with fewer than 2 samples
program_counts = synthetic_df['Degree Program'].value_counts()
valid_programs = program_counts[program_counts >= 2].index
synthetic_df = synthetic_df[synthetic_df['Degree Program'].isin(valid_programs)].reset_index(drop=True)

# ✅ Save final dataset
synthetic_df.to_csv('new_university_dataset.csv', index=False)
print("✅ Final training dataset saved as 'new_university_dataset.csv'")

# --- 5. Save Unique Course Names (Optional) ---

sorted_courses = sorted(unique_courses)
with open("unique_courses.txt", "w") as f:
    for course in sorted_courses:
        f.write(course + "\n")

print(f"📄 Total unique courses found: {len(sorted_courses)}")
print("📁 Course list saved to 'unique_courses.txt'")

# --- 6. Optional Debug Info ---

print("ℹ️ Programs with <2 samples (should be empty):")
print(synthetic_df['Degree Program'].value_counts()[synthetic_df['Degree Program'].value_counts() < 2])

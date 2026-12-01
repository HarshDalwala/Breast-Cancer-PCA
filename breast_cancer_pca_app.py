import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pickle

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB


# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Breast Cancer - Dimension Reduction",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Breast Cancer - Dimension Reduction")
st.caption("Classification with Principal Component Analysis (PCA)")


# ---------------------------------------------------------
# Data Collection
# ---------------------------------------------------------
base_folder = Path(
    r"C:\Users\admin\Desktop\Tops Technology\Machine Learning\data set\0 Projects\0 Final Projects\Project 6 - Dimention reduction technique - breast cancer\Breast Cancer Wisconsin.csv"
)

# If the full path is unavailable, check the Python file's folder.
if not base_folder.exists():
    local_folder = Path(__file__).resolve().parent
    possible_files = [
        local_folder / "Breast Cancer Wisconsin.csv",
        local_folder / "Breast_Cancer_Wisconsin.csv"
    ]

    dataset_path = next(
        (file for file in possible_files if file.exists()),
        None
    )
else:
    dataset_path = base_folder

if dataset_path is None:
    st.error(
        "Dataset file not found. Please check the CSV path or keep "
        "'Breast Cancer Wisconsin.csv' in the same folder as this Python file."
    )
    st.stop()

df_original = pd.read_csv(dataset_path)


# ---------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------
df = df_original.copy()

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Remove columns that contain no useful values
empty_columns = [
    column for column in df.columns
    if df[column].isna().all()
]

if empty_columns:
    df.drop(columns=empty_columns, inplace=True)

# Remove identifier column; it is not a medical measurement.
if "id" in df.columns:
    df.drop(columns=["id"], inplace=True)

target_column = "diagnosis"

if target_column not in df.columns:
    st.error("Target column 'diagnosis' was not found in the dataset.")
    st.stop()

# Remove duplicate records
duplicate_count = int(df.duplicated().sum())
df.drop_duplicates(inplace=True)

# Remove rows with missing target
df.dropna(subset=[target_column], inplace=True)

# Get numerical feature columns
feature_columns = [
    column for column in df.columns
    if column != target_column
]

for column in feature_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Fill missing feature values using median
for column in feature_columns:
    if df[column].isnull().sum() > 0:
        df[column] = df[column].fillna(df[column].median())

# Remove rows with any remaining missing values
df.dropna(inplace=True)

if df.empty:
    st.error("No usable records remain after data cleaning.")
    st.stop()

class_labels = sorted(df[target_column].astype(str).unique().tolist())

if len(class_labels) != 2:
    st.error("This project expects two diagnosis classes: B and M.")
    st.stop()

# Encode target: B = 0, M = 1 (alphabetical class mapping)
class_mapping = {label: index for index, label in enumerate(class_labels)}
reverse_class_mapping = {value: key for key, value in class_mapping.items()}

y = df[target_column].astype(str).map(class_mapping)
X = df[feature_columns].copy()


# ---------------------------------------------------------
# Sidebar Navigation ONLY
# ---------------------------------------------------------
st.sidebar.header("Navigation")

if "active_section" not in st.session_state:
    st.session_state.active_section = "Data Collection"

if st.sidebar.button("Data Collection", use_container_width=True):
    st.session_state.active_section = "Data Collection"

if st.sidebar.button("Data Cleaning", use_container_width=True):
    st.session_state.active_section = "Data Cleaning"

if st.sidebar.button("EDA - Exploratory Data Analysis", use_container_width=True):
    st.session_state.active_section = "EDA"

if st.sidebar.button("Train-Test Split", use_container_width=True):
    st.session_state.active_section = "Train-Test Split"

if st.sidebar.button("Feature Scaling", use_container_width=True):
    st.session_state.active_section = "Feature Scaling"

if st.sidebar.button("Dimension Reduction - PCA", use_container_width=True):
    st.session_state.active_section = "PCA"

if st.sidebar.button("Model Training - Before vs After PCA", use_container_width=True):
    st.session_state.active_section = "Model Training"

if st.sidebar.button("Best Model", use_container_width=True):
    st.session_state.active_section = "Best Model"

if st.sidebar.button("Prediction", use_container_width=True):
    st.session_state.active_section = "Prediction"

active_section = st.session_state.active_section


# ---------------------------------------------------------
# Model List
# ---------------------------------------------------------
model_list = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "Gradient Boosting",
    "K-Nearest Neighbors",
    "AdaBoost",
    "Support Vector Machine",
    "Gaussian Naive Bayes",
    "Extra Trees",
    "Hist Gradient Boosting"
]


# ---------------------------------------------------------
# Main Screen: Section-specific Settings
# ---------------------------------------------------------
test_size = st.session_state.get("test_size", 0.2)
random_state = st.session_state.get("random_state", 42)
pca_components = st.session_state.get("pca_components", 10)

analysis_type = None
selected_column = None

if active_section == "Train-Test Split":
    st.header("Train-Test Split Settings")

    test_size = st.slider(
        "Select Test Size",
        min_value=0.1,
        max_value=0.5,
        value=float(test_size),
        step=0.1,
        key="test_size"
    )

    random_state = st.number_input(
        "Select Random State",
        min_value=0,
        max_value=1000,
        value=int(random_state),
        step=1,
        key="random_state"
    )

elif active_section == "PCA":
    st.header("PCA Settings")

    pca_components = st.slider(
        "Select Number of Principal Components",
        min_value=2,
        max_value=len(feature_columns),
        value=min(int(pca_components), len(feature_columns)),
        step=1,
        key="pca_components"
    )

elif active_section == "EDA":
    st.header("EDA - Exploratory Data Analysis")

    analysis_type = st.selectbox(
        "Select Analysis Type",
        [
            "Target Distribution",
            "Univariate Analysis",
            "Correlation Heatmap"
        ],
        key="eda_analysis_type"
    )

    if analysis_type == "Univariate Analysis":
        selected_column = st.selectbox(
            "Select Feature",
            feature_columns,
            key="eda_feature"
        )


# ---------------------------------------------------------
# Train-Test Split
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=float(test_size),
    random_state=int(random_state),
    stratify=y
)


# ---------------------------------------------------------
# Feature Scaling
# Fit scaler only on training data.
# ---------------------------------------------------------
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ---------------------------------------------------------
# Dimension Reduction using PCA
# Fit PCA only on scaled training data.
# ---------------------------------------------------------
pca = PCA(n_components=int(pca_components))

X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

pca_columns = [
    f"PC{i + 1}" for i in range(int(pca_components))
]

X_train_pca_df = pd.DataFrame(
    X_train_pca,
    columns=pca_columns,
    index=X_train.index
)

X_test_pca_df = pd.DataFrame(
    X_test_pca,
    columns=pca_columns,
    index=X_test.index
)

explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

pca_variance_df = pd.DataFrame({
    "Principal Component": pca_columns,
    "Explained Variance Ratio": explained_variance,
    "Cumulative Explained Variance": cumulative_variance
})


# ---------------------------------------------------------
# Clear Old Models if Settings Change
# ---------------------------------------------------------
current_training_config = (
    float(test_size),
    int(random_state),
    int(pca_components)
)

if (
    "saved_training_config" in st.session_state
    and st.session_state.saved_training_config != current_training_config
):
    for key in [
        "trained_models",
        "model_results",
        "best_model",
        "best_model_name",
        "best_model_approach",
        "saved_training_config"
    ]:
        st.session_state.pop(key, None)


# ---------------------------------------------------------
# Model Creation
# ---------------------------------------------------------
def create_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            random_state=int(random_state)
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=int(random_state)
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            random_state=int(random_state),
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=int(random_state)
        ),

        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=5
        ),

        "AdaBoost": AdaBoostClassifier(
            random_state=int(random_state)
        ),

        "Support Vector Machine": SVC(
            probability=True,
            random_state=int(random_state)
        ),

        "Gaussian Naive Bayes": GaussianNB(),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=150,
            random_state=int(random_state),
            n_jobs=-1
        ),

        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            random_state=int(random_state)
        )
    }


# ---------------------------------------------------------
# Model Evaluation
# ---------------------------------------------------------
def evaluate_model(model, x_test_data, y_test_data):
    prediction = model.predict(x_test_data)

    return {
        "Accuracy": accuracy_score(y_test_data, prediction),
        "Precision": precision_score(
            y_test_data,
            prediction,
            average="weighted",
            zero_division=0
        ),
        "Recall": recall_score(
            y_test_data,
            prediction,
            average="weighted",
            zero_division=0
        ),
        "F1 Score": f1_score(
            y_test_data,
            prediction,
            average="weighted",
            zero_division=0
        )
    }


# ---------------------------------------------------------
# Download Model
# Save model with scaler, PCA and feature details.
# ---------------------------------------------------------
def download_model(
    model,
    model_name,
    approach,
    file_name,
    button_label
):
    model_package = {
        "model": model,
        "model_name": model_name,
        "approach": approach,
        "scaler": scaler,
        "pca": pca if approach == "PCA" else None,
        "feature_columns": feature_columns,
        "target_column": target_column,
        "class_mapping": class_mapping,
        "pca_components": int(pca_components) if approach == "PCA" else None
    }

    model_bytes = pickle.dumps(model_package)

    st.download_button(
        label=button_label,
        data=model_bytes,
        file_name=file_name,
        mime="application/octet-stream"
    )


# ---------------------------------------------------------
# Data Collection
# ---------------------------------------------------------
if active_section == "Data Collection":
    st.header("Data Collection")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", f"{df_original.shape[0]:,}")
    col2.metric("Original Columns", df_original.shape[1])
    col3.metric("Target Column", target_column)

    st.subheader("Dataset Path")
    st.write(str(dataset_path))

    st.subheader("Dataset Preview")
    st.dataframe(df_original.head(), use_container_width=True)

    st.subheader("Dataset Columns")
    st.write(df_original.columns.tolist())

    st.subheader("Dataset Information")
    info_df = pd.DataFrame({
        "Column": df_original.columns,
        "Data Type": df_original.dtypes.astype(str).values,
        "Missing Values": df_original.isnull().sum().values
    })
    st.dataframe(info_df, use_container_width=True)

    st.subheader("Diagnosis Distribution")
    target_counts = df[target_column].value_counts().reset_index()
    target_counts.columns = ["Diagnosis", "Count"]

    chart = px.pie(
        target_counts,
        names="Diagnosis",
        values="Count",
        title="Benign vs Malignant Distribution"
    )
    st.plotly_chart(chart, use_container_width=True)


# ---------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------
elif active_section == "Data Cleaning":
    st.header("Data Cleaning")

    col1, col2, col3 = st.columns(3)
    col1.metric("Original Rows", f"{df_original.shape[0]:,}")
    col2.metric("Cleaned Rows", f"{df.shape[0]:,}")
    col3.metric("Duplicates Removed", f"{duplicate_count}")

    st.subheader("Missing Values Before Cleaning")
    missing_before = df_original.isnull().sum().reset_index()
    missing_before.columns = ["Column", "Missing Values"]
    st.dataframe(missing_before, use_container_width=True)

    st.subheader("Missing Values After Cleaning")
    missing_after = df.isnull().sum().reset_index()
    missing_after.columns = ["Column", "Missing Values"]
    st.dataframe(missing_after, use_container_width=True)

    st.subheader("Columns Removed")
    st.write("Identifier column removed: id")
    st.write("Completely empty column(s) removed:", empty_columns)

    st.subheader("Cleaning Steps")
    st.write("1. Removed extra spaces from column names.")
    st.write("2. Removed completely empty columns.")
    st.write("3. Removed ID because it is only an identifier.")
    st.write("4. Removed duplicate records.")
    st.write("5. Filled missing numerical feature values using median.")
    st.write("6. Removed rows with missing target or remaining missing values.")

    st.subheader("Cleaned Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)


# ---------------------------------------------------------
# EDA
# ---------------------------------------------------------
elif active_section == "EDA":
    if analysis_type == "Target Distribution":
        target_counts = df[target_column].value_counts().reset_index()
        target_counts.columns = ["Diagnosis", "Count"]

        col1, col2 = st.columns(2)

        with col1:
            chart = px.bar(
                target_counts,
                x="Diagnosis",
                y="Count",
                title="Diagnosis Count"
            )
            st.plotly_chart(chart, use_container_width=True)

        with col2:
            chart = px.pie(
                target_counts,
                names="Diagnosis",
                values="Count",
                title="Diagnosis Percentage"
            )
            st.plotly_chart(chart, use_container_width=True)

    elif analysis_type == "Univariate Analysis":
        col1, col2 = st.columns(2)

        chart1 = px.histogram(
            df,
            x=selected_column,
            color=target_column,
            title=f"Distribution of {selected_column} by Diagnosis"
        )
        col1.plotly_chart(chart1, use_container_width=True)

        chart2 = px.box(
            df,
            x=target_column,
            y=selected_column,
            color=target_column,
            title=f"{selected_column} Boxplot by Diagnosis"
        )
        col2.plotly_chart(chart2, use_container_width=True)

    elif analysis_type == "Correlation Heatmap":
        correlation = df[feature_columns].corr()

        chart = px.imshow(
            correlation,
            text_auto=False,
            aspect="auto",
            title="Feature Correlation Heatmap"
        )
        st.plotly_chart(chart, use_container_width=True)


# ---------------------------------------------------------
# Train-Test Split Summary
# ---------------------------------------------------------
elif active_section == "Train-Test Split":
    st.header("Train-Test Split Summary")

    st.write(f"X Train Shape: {X_train.shape}")
    st.write(f"X Test Shape: {X_test.shape}")
    st.write(f"Y Train Shape: {y_train.shape}")
    st.write(f"Y Test Shape: {y_test.shape}")

    st.write("Training Class Distribution:")
    st.write(y_train.map(reverse_class_mapping).value_counts())

    st.write("Testing Class Distribution:")
    st.write(y_test.map(reverse_class_mapping).value_counts())

    st.success(
        "Train-test split completed using stratify=y, so class proportions "
        "are maintained in both datasets."
    )


# ---------------------------------------------------------
# Feature Scaling
# ---------------------------------------------------------
elif active_section == "Feature Scaling":
    st.header("Feature Scaling - StandardScaler")

    st.write(f"Original Feature Count: {len(feature_columns)}")

    st.subheader("Before Scaling")
    st.dataframe(X_train.head(), use_container_width=True)

    scaled_df = pd.DataFrame(
        X_train_scaled,
        columns=feature_columns,
        index=X_train.index
    )

    st.subheader("After Scaling")
    st.dataframe(scaled_df.head(), use_container_width=True)

    scaling_summary = pd.DataFrame({
        "Feature": feature_columns,
        "Training Mean After Scaling": scaled_df.mean().values,
        "Training Standard Deviation": scaled_df.std(ddof=0).values
    })

    st.subheader("Scaling Summary")
    st.dataframe(scaling_summary, use_container_width=True)

    st.success(
        "StandardScaler fitted only on training data and applied to test data."
    )


# ---------------------------------------------------------
# Dimension Reduction - PCA
# ---------------------------------------------------------
elif active_section == "PCA":
    st.header("Dimension Reduction using PCA")

    original_count = len(feature_columns)
    reduced_count = int(pca_components)
    retained_variance = float(cumulative_variance[-1])

    col1, col2, col3 = st.columns(3)
    col1.metric("Original Features", original_count)
    col2.metric("PCA Components", reduced_count)
    col3.metric("Variance Retained", f"{retained_variance * 100:.2f}%")

    st.subheader("Explained Variance by Component")

    variance_chart = px.bar(
        pca_variance_df,
        x="Principal Component",
        y="Explained Variance Ratio",
        title="Explained Variance Ratio"
    )
    st.plotly_chart(variance_chart, use_container_width=True)

    st.subheader("Cumulative Explained Variance")

    cumulative_chart = px.line(
        pca_variance_df,
        x="Principal Component",
        y="Cumulative Explained Variance",
        markers=True,
        title="Cumulative Explained Variance"
    )
    st.plotly_chart(cumulative_chart, use_container_width=True)

    st.subheader("PCA Variance Table")
    st.dataframe(pca_variance_df, use_container_width=True)

    st.subheader("Reduced Training Dataset")
    st.dataframe(X_train_pca_df.head(), use_container_width=True)

    st.subheader("Dimension Comparison")
    comparison_df = pd.DataFrame({
        "Stage": ["Before PCA", "After PCA"],
        "Number of Features": [original_count, reduced_count]
    })

    comparison_chart = px.bar(
        comparison_df,
        x="Stage",
        y="Number of Features",
        text="Number of Features",
        title="Feature Count Before and After PCA"
    )
    st.plotly_chart(comparison_chart, use_container_width=True)

    if reduced_count >= 2:
        visual_df = pd.DataFrame({
            "PC1": X_train_pca[:, 0],
            "PC2": X_train_pca[:, 1],
            "Diagnosis": y_train.map(reverse_class_mapping).values
        })

        st.subheader("PCA 2D Visualization")
        pca_scatter = px.scatter(
            visual_df,
            x="PC1",
            y="PC2",
            color="Diagnosis",
            title="First Two Principal Components"
        )
        st.plotly_chart(pca_scatter, use_container_width=True)

    st.info(
        "PCA is fitted only on scaled training data. The same fitted PCA "
        "transforms the test data. Select component count above to change "
        "the retained variance."
    )


# ---------------------------------------------------------
# Model Training - Compare Before and After PCA
# ---------------------------------------------------------
elif active_section == "Model Training":
    st.header("Model Training - Before vs After PCA")

    st.write(
        "The same 10 classification models will be trained twice: "
        "once using all scaled original features and once using PCA components."
    )

    if st.button("Train All 10 Models - Before and After PCA"):
        all_models = create_models()
        trained_models = {}
        result_list = []

        progress = st.progress(0)
        status = st.empty()

        total_runs = len(all_models) * 2
        run_number = 0

        approaches = {
            "Original Features": (X_train_scaled, X_test_scaled),
            "PCA Features": (X_train_pca, X_test_pca)
        }

        for approach, (train_data, test_data) in approaches.items():
            for name, base_model in all_models.items():
                run_number += 1
                status.write(f"Training {name} - {approach}")

                model = create_models()[name]
                model.fit(train_data, y_train)

                model_key = f"{name} | {approach}"
                trained_models[model_key] = {
                    "model": model,
                    "approach": approach
                }

                scores = evaluate_model(
                    model,
                    test_data,
                    y_test
                )

                scores["Model"] = name
                scores["Approach"] = approach
                scores["Features Used"] = (
                    len(feature_columns)
                    if approach == "Original Features"
                    else int(pca_components)
                )

                result_list.append(scores)
                progress.progress(run_number / total_runs)

        results_df = pd.DataFrame(result_list)
        results_df.sort_values(
            ["F1 Score", "Accuracy"],
            ascending=False,
            inplace=True
        )
        results_df.reset_index(drop=True, inplace=True)

        st.session_state.trained_models = trained_models
        st.session_state.model_results = results_df
        st.session_state.saved_training_config = current_training_config

        st.success("All 20 model experiments completed successfully!")
        status.empty()

    if "model_results" in st.session_state:
        results_df = st.session_state.model_results

        st.subheader("Model Performance Comparison")
        st.dataframe(results_df, use_container_width=True)

        st.subheader("F1 Score Comparison")
        f1_chart = px.bar(
            results_df,
            x="Model",
            y="F1 Score",
            color="Approach",
            barmode="group",
            title="F1 Score - Original Features vs PCA Features"
        )
        st.plotly_chart(f1_chart, use_container_width=True)

        st.subheader("Accuracy Comparison")
        accuracy_chart = px.bar(
            results_df,
            x="Model",
            y="Accuracy",
            color="Approach",
            barmode="group",
            title="Accuracy - Original Features vs PCA Features"
        )
        st.plotly_chart(accuracy_chart, use_container_width=True)

        st.subheader("Download Specific Model")
        selected_model_key = st.selectbox(
            "Select model and approach to download",
            list(st.session_state.trained_models.keys()),
            key="download_pca_model"
        )

        selected_bundle = st.session_state.trained_models[selected_model_key]

        download_model(
            selected_bundle["model"],
            selected_model_key,
            selected_bundle["approach"],
            selected_model_key.lower().replace(" ", "_").replace("|", "and") + ".pkl",
            "Download Selected Model"
        )

    else:
        st.info(
            "Click the button to train and compare all 10 models "
            "on both original and PCA-reduced features."
        )


# ---------------------------------------------------------
# Best Model
# ---------------------------------------------------------
elif active_section == "Best Model":
    st.header("Best Model Selection")

    if "model_results" in st.session_state:
        results_df = st.session_state.model_results.copy()

        # Select the model with the highest weighted F1 Score.
        best_row = results_df.iloc[0]
        best_model_key = (
            f"{best_row['Model']} | {best_row['Approach']}"
        )

        best_bundle = st.session_state.trained_models[best_model_key]
        best_model = best_bundle["model"]
        best_approach = best_bundle["approach"]
        best_model_name = best_row["Model"]

        st.subheader("All Model Results")
        st.dataframe(results_df, use_container_width=True)

        st.success(
            f"Best Model: {best_model_name} ({best_approach})"
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{best_row['Accuracy']:.4f}")
        col2.metric("Precision", f"{best_row['Precision']:.4f}")
        col3.metric("Recall", f"{best_row['Recall']:.4f}")
        col4.metric("F1 Score", f"{best_row['F1 Score']:.4f}")

        st.session_state.best_model = best_model
        st.session_state.best_model_name = best_model_name
        st.session_state.best_model_approach = best_approach

        download_model(
            best_model,
            best_model_name,
            best_approach,
            "breast_cancer_best_model.pkl",
            "Download Best Model"
        )

        if best_approach == "PCA Features":
            best_test_data = X_test_pca
        else:
            best_test_data = X_test_scaled

        y_pred = best_model.predict(best_test_data)

        st.subheader("Confusion Matrix")
        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        )

        cm_df = pd.DataFrame(
            cm,
            index=["Actual B", "Actual M"],
            columns=["Predicted B", "Predicted M"]
        )
        st.dataframe(cm_df, use_container_width=True)

        st.subheader("Classification Report")
        report = classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=[
                reverse_class_mapping[0],
                reverse_class_mapping[1]
            ],
            zero_division=0
        )
        st.text(report)

        st.caption(
            "The best model is selected by the highest weighted F1 Score "
            "among the evaluated experiments. Test-set selection can make "
            "the reported score optimistic; use cross-validation for a "
            "more rigorous final model selection."
        )

    else:
        st.info("First train all 10 models in the Model Training section.")


# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------
elif active_section == "Prediction":
    st.header("Breast Cancer Classification")
    st.write("Enter the 30 numerical measurements to predict the dataset class.")

    if "best_model" not in st.session_state:
        st.warning("Please train all 10 models and select the Best Model first.")
    else:
        best_model = st.session_state.best_model
        best_model_name = st.session_state.best_model_name
        best_approach = st.session_state.best_model_approach

        st.info(
            f"Prediction Model: {best_model_name} | "
            f"Input Type: {best_approach}"
        )

        with st.form("breast_cancer_prediction_form"):
            st.subheader("Enter Feature Values")

            input_values = {}
            input_columns = st.columns(3)

            for index, feature in enumerate(feature_columns):
                column_box = input_columns[index % 3]

                minimum = float(df[feature].min())
                maximum = float(df[feature].max())
                default = float(df[feature].median())

                if minimum == maximum:
                    input_values[feature] = column_box.number_input(
                        feature,
                        value=default,
                        format="%.5f",
                        key=f"input_{feature}"
                    )
                else:
                    input_values[feature] = column_box.number_input(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        format="%.5f",
                        key=f"input_{feature}"
                    )

            predict_button = st.form_submit_button(
                "Predict Diagnosis",
                use_container_width=True
            )

        if predict_button:
            input_df = pd.DataFrame(
                [input_values],
                columns=feature_columns
            )

            input_scaled = scaler.transform(input_df)

            if best_approach == "PCA Features":
                final_input = pca.transform(input_scaled)
            else:
                final_input = input_scaled

            prediction = int(best_model.predict(final_input)[0])
            predicted_label = reverse_class_mapping[prediction]

            st.subheader("Prediction Result")

            if predicted_label == "B":
                st.success("Predicted Class: Benign (B)")
            else:
                st.warning("Predicted Class: Malignant (M)")

            if hasattr(best_model, "predict_proba"):
                probabilities = best_model.predict_proba(final_input)[0]

                probability_df = pd.DataFrame({
                    "Diagnosis": [
                        reverse_class_mapping[int(label)]
                        for label in best_model.classes_
                    ],
                    "Probability": probabilities
                })

                probability_df["Diagnosis"] = probability_df["Diagnosis"].map({
                    "B": "Benign",
                    "M": "Malignant"
                })

                st.subheader("Class Probabilities")
                st.dataframe(probability_df, use_container_width=True)

                probability_chart = px.bar(
                    probability_df,
                    x="Diagnosis",
                    y="Probability",
                    title="Prediction Probability",
                    text_auto=".3f"
                )
                st.plotly_chart(
                    probability_chart,
                    use_container_width=True
                )

            st.caption(
                "Academic dataset prediction only. This application is not "
                "a medical diagnostic tool and must not be used for clinical decisions."
            )

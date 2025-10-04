import streamlit as st
import pandas as pd
import ast
import boto3 
from transformers import pipeline
# --- Page Configuration ---
st.set_page_config(
    page_title="AI Handoff Assistant",
    page_icon="🩺",
    layout="wide"
)

# --- AWS Connection ---
# Boto3 will automatically use the credentials you configured on your computer with the AWS CLI.
@st.cache_resource # Cache the connection so it doesn't reconnect constantly
def get_aws_client():
    return boto3.client('comprehendmedical', region_name='us-east-1')


@st.cache_resource
def get_summarizer():
    # This will download the model the first time it's run.
    # 't5-small' is a good balance of performance and size for a local app.
    return pipeline("summarization", model="t5-small")

comprehend_medical = get_aws_client()
summarizer = get_summarizer()


# --- Helper Functions ---
@st.cache_data
def load_data():
    df = pd.read_csv('enriched_notes.csv')
    df['MEDICAL_CONDITION'] = df['MEDICAL_CONDITION'].apply(ast.literal_eval)
    return df

# This is the analysis function from our Colab notebook
def get_structured_summary(text):
    summary = {
        'MEDICAL_CONDITION': [],
        'MEDICATION': [],
        'TEST_TREATMENT_PROCEDURE': [],
        'ANATOMY': []
    }
    try:
        response = comprehend_medical.detect_entities_v2(Text=text)
        entities = response['Entities']
        for entity in entities:
            category = entity['Category']
            if category in summary:
                summary[category].append(entity['Text'])
        for category in summary:
            summary[category] = list(set(summary[category]))
        return summary
    except Exception as e:
        st.error(f"AWS Error: {e}")
        return {key: [] for key in summary}

# --- Main App UI ---
df = load_data()

st.title("🩺 AI-Powered Patient Handoff Dashboard")
st.write("A searchable dashboard of clinical notes enriched by AWS Comprehend Medical.")
st.divider() # Adds a horizontal line

# --- NEW SECTION: Real-Time Analysis ---
st.header("Analyze a New Note")
new_note_text = st.text_area("Paste a clinical note or dialogue here:", height=150)

if st.button("Analyze New Note"):
    if new_note_text.strip():
        with st.spinner("Step 1/2: Extracting entities with AWS Comprehend..."):
            structured_summary = get_structured_summary(new_note_text)
        
        st.subheader("Extractive Summary (Keywords):")
        st.write(f"**Medical Conditions:** {', '.join(structured_summary['MEDICAL_CONDITION'])}")
        st.write(f"**Treatments:** {', '.join(structured_summary['TEST_TREATMENT_PROCEDURE'])}")
        
        # NEW: Create a prompt for the summarization model
        prompt_text = (
            f"Summarize the following for a clinical handoff note: "
            f"The patient presents with the following conditions: {', '.join(structured_summary['MEDICAL_CONDITION'])}. "
            f"Past treatments and procedures include: {', '.join(structured_summary['TEST_TREATMENT_PROCEDURE'])}."
        )

        with st.spinner("Step 2/2: Generating narrative summary with LLM... (may be slow on CPU)"):
            # Use the summarizer to generate the abstractive summary
            
            abstractive_summary = summarizer(prompt_text, max_length=60, min_length=15)
            
        st.subheader("Abstractive Summary (Narrative):")
        st.success(abstractive_summary[0]['summary_text'])

    else:
        st.warning("Please paste some text into the box to analyze.")

st.divider()

# --- Search Functionality ---
# --- Search Functionality (from before) ---
st.header("Search Existing Patient Notes")
# ... (The rest of the search code is the same as before)
search_term = st.text_input("Enter a keyword to search for (e.g., 'hypertension', 'migraine', 'chest pain'):")
if search_term:
    results_df = df[df['MEDICAL_CONDITION'].astype(str).str.contains(search_term, case=False)]
    st.subheader(f"Found {len(results_df)} notes matching '{search_term}'")
    if not results_df.empty:
        for index, row in results_df.iterrows():
            with st.expander(f"**Note ID: {row['ID']}** - Patient with '{', '.join(row['MEDICAL_CONDITION'])}'"):
                st.markdown("#### Dialogue")
                st.text(row['dialogue'])
                st.markdown("#### AI-Extracted Summary")
                st.write(f"**Medical Conditions:** {', '.join(row['MEDICAL_CONDITION'])}")
                st.write(f"**Medications:** {row.get('MEDICATION', '[]')}")
                st.write(f"**Treatments:** {row.get('TEST_TREATMENT_PROCEDURE', '[]')}")
                st.write(f"**Anatomy:** {row.get('ANATOMY', '[]')}")
    else:
        st.warning("No notes found with that keyword.")
else:
    st.info("Enter a keyword above to start searching the clinical notes.")

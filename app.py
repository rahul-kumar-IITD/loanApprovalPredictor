import gradio as gr
import joblib
import pandas as pd

# 1. Load the saved model and the preprocessor
try:
    model = joblib.load('loan_approval_model.joblib')
    preprocessor = joblib.load('preprocessor.joblib')
    print("Model and preprocessor loaded successfully.")
except FileNotFoundError:
    print("Error: Make sure 'loan_approval_model.joblib' and 'preprocessor.joblib' are in the same directory.")
    # You might want to exit or handle this error appropriately
    exit()


# 2. Define the prediction function
def predict_loan_approval(
    person_age, person_gender, person_education, person_income,
    person_emp_exp, person_home_ownership, loan_amnt, loan_intent,
    loan_int_rate, loan_percent_income, cb_person_cred_hist_length,
    credit_score, previous_loan_defaults_on_file
):
    """
    Takes user inputs, preprocesses them using the saved transformer,
    and returns the model's prediction.
    """
    
    # 3. Create a pandas DataFrame from the user's input
    # The column names MUST match the names in the original DataFrame before preprocessing
    input_data = {
        'person_age': [person_age],
        'person_gender': [person_gender],
        'person_education': [person_education],
        'person_income': [person_income],
        'person_emp_exp': [person_emp_exp],
        'person_home_ownership': [person_home_ownership],
        'loan_amnt': [loan_amnt],
        'loan_intent': [loan_intent],
        'loan_int_rate': [loan_int_rate],
        'loan_percent_income': [loan_percent_income],
        'cb_person_cred_hist_length': [cb_person_cred_hist_length],
        'credit_score': [credit_score],
        'previous_loan_defaults_on_file': [previous_loan_defaults_on_file]
    }
    
    # The column order must also match the original DataFrame
    original_columns = [
        'person_age', 'person_gender', 'person_education', 'person_income',
        'person_emp_exp', 'person_home_ownership', 'loan_amnt', 'loan_intent',
        'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length',
        'credit_score', 'previous_loan_defaults_on_file'
    ]
    
    features_df = pd.DataFrame.from_dict(input_data)
    features_df = features_df[original_columns] # Ensure the order is correct

    # 4. Use the loaded preprocessor to transform the input data
    # This will correctly apply OneHotEncoding to 'loan_intent' and pass other columns through
    processed_features = preprocessor.transform(features_df)

    # 5. Make a prediction
    prediction = model.predict(processed_features)
    
    # 6. Return a user-friendly result
    if prediction[0] == 1:
        return "Loan Approved 👍"
    else:
        return "Loan Not Approved 👎"

# 7. Create the Gradio Interface
with gr.Blocks() as iface:
    gr.Markdown("# Loan Approval Prediction")
    gr.Markdown("Enter the applicant's details to predict the loan approval status.")
    
    with gr.Row():
        person_age = gr.Number(label="Person Age", value=25)
        person_income = gr.Number(label="Person Annual Income", value=50000)
        person_emp_exp = gr.Number(label="Employment Experience (Years)", value=5)
    
    with gr.Row():
        person_gender = gr.Dropdown(choices=["female", "male"], label="Gender")
        person_education = gr.Dropdown(
            choices=['High School', 'Associate', 'Bachelor', 'Master', 'Doctorate'],
            label="Education Level"
        )
        person_home_ownership = gr.Dropdown(
            choices=['MORTGAGE', 'RENT', 'OTHER', 'OWN'],
            label="Home Ownership"
        )
        
    with gr.Row():
        loan_amnt = gr.Number(label="Loan Amount Requested", value=10000)
        loan_int_rate = gr.Number(label="Loan Interest Rate (%)", value=11.0)
        loan_intent = gr.Dropdown(
            choices=['PERSONAL', 'EDUCATION', 'MEDICAL', 'VENTURE', 'HOMEIMPROVEMENT', 'DEBTCONSOLIDATION'],
            label="Loan Intent"
        )

    with gr.Row():
        loan_percent_income = gr.Slider(minimum=0.0, maximum=1.0, label="Loan as Percent of Income", value=0.2)
        credit_score = gr.Number(label="Credit Score", value=650)
        cb_person_cred_hist_length = gr.Number(label="Credit History Length (Years)", value=4)

    with gr.Row():
        previous_loan_defaults_on_file = gr.Radio(
            choices=["No", "Yes"],
            label="Previous Defaults on File?"
        )

    predict_btn = gr.Button("Predict Loan Approval")
    output_text = gr.Textbox(label="Prediction Result")

    predict_btn.click(
        fn=predict_loan_approval,
        inputs=[
            person_age, person_gender, person_education, person_income,
            person_emp_exp, person_home_ownership, loan_amnt, loan_intent,
            loan_int_rate, loan_percent_income, cb_person_cred_hist_length,
            credit_score, previous_loan_defaults_on_file
        ],
        outputs=output_text
    )

# Launch the app
if __name__ == "__main__":
    iface.launch()
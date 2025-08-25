from huggingface_hub import InferenceClient
import gradio as gr
from docx import Document 
import pdfplumber
from PyPDF2 import PdfMerger
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
import textwrap
import time
from dotenv import load_dotenv
import os
from transformers import AutoTokenizer, AutoModelForDocumentQuestionAnswering

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

load_dotenv()
api_key = os.getenv("HUGGINGFACE_API_KEY")

def extract_text_from_pdf(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

def chat_with_pdf(pdf_file, prompt):
    client = InferenceClient(
        "mistralai/Mistral-7B-Instruct-v0.3",
        token=api_key
    )

    processed_text = extract_text_from_pdf(pdf_file.name)

    try:
        response = client.chat_completion(
            messages=[
                {"role": "user", "content": prompt + "\n\n" + processed_text}
            ],
            max_tokens=8000,
            stream=False
        )

        chat_response = response.choices[0].message.content
    except Exception as e:
        chat_response = f"An error occurred: {str(e)}"

    return chat_response

def generate_questions(pdf_file, taxonomy_levels, question_type, learning_level, custom_prompt, number_of_questions, progress=gr.Progress(track_tqdm=True)):
    taxonomy_prompts = {
        "Remember": "Generate questions that test recalling of facts and basic concepts.",
        "Understand": "Generate questions that test the understanding and explanation of ideas.",
        "Apply": "Generate questions that test the application of information in new situations.",
        "Analyze": "Generate questions that test analyzing information and relationships.",
        "Evaluate": "Generate questions that require making judgments and justifying decisions.",
        "Create": "Generate questions that require producing new or original work."
    }
    
    question_type_prompts = {
        "Objective": "Generate objective-based questions (e.g., multiple-choice, true/false).",
        "Subjective": "Generate subjective-based questions (e.g., essay, short answer).",
        "Problem-Solving": "Generate problem-solving based questions (e.g., case studies, applied scenarios)."
    }
    
    learning_level_prompts = {
        "Beginner": "Adjust the questions for beginner learners.",
        "Intermediate": "Adjust the questions for intermediate learners.",
        "Advanced": "Adjust the questions for advanced learners."
    }
    
    prompt = f"Please generate exactly {number_of_questions} questions. "
    prompt += " ".join([taxonomy_prompts.get(level, "") for level in taxonomy_levels]) + " "
    prompt += question_type_prompts.get(question_type, "") + " "
    prompt += learning_level_prompts.get(learning_level, "") + " " + custom_prompt
    
    progress(0, desc="Preparing request...")
    time.sleep(1)
    progress(0.5, desc="Generating questions...")
    result = chat_with_pdf(pdf_file, prompt)
    progress(1, desc="Done!")
    
    pdf_filename = generate_pdf(result)
    
    return prompt, result, pdf_filename

def generate_pdf(response_text):
    output_directory = "output"
    os.makedirs(output_directory, exist_ok=True)
    pdf_filename = os.path.join(output_directory, "Generated_Questions.pdf")
    
    c = canvas.Canvas(pdf_filename, pagesize=letter)
    width, height = letter
    
    max_width = width - 2 * inch
    wrapped_text = ""
    
    for line in response_text.splitlines():
        wrapped_lines = textwrap.wrap(line, width=80)
        wrapped_text += "\n".join(wrapped_lines) + "\n"

    text_object = c.beginText(1 * inch, height - 1 * inch)
    text_object.setFont("Helvetica", 12)
    
    for line in wrapped_text.splitlines():
        if text_object.getY() < inch:
            c.drawText(text_object)
            c.showPage()
            text_object = c.beginText(1 * inch, height - 1 * inch)
            text_object.setFont("Helvetica", 12)
        text_object.textLine(line)
    
    c.drawText(text_object)
    c.showPage()
    c.save()

    return pdf_filename

# def merge_pdfs(pdf_files, output_filename):
#     merger = PdfMerger()
#     for pdf_file in pdf_files:
#         merger.append(pdf_file)
#     merger.write(output_filename)
#     merger.close()

#     return output_filename

def extract_pdf_preview(pdf_file):
    try:
        with pdfplumber.open(pdf_file.name) as pdf:
            first_page = pdf.pages[0]
            preview_text = first_page.extract_text()
            preview_text = preview_text[:500]
            return preview_text
    except Exception as e:
        return f"An error occurred while extracting the preview: {str(e)}"

import gradio as gr
import time

def generate_docx(response_text):
    output_directory = "output"
    os.makedirs(output_directory, exist_ok=True)
    docx_filename = os.path.join(output_directory, "Generated_Questions.docx")
    
    doc = Document()
    doc.add_heading("Generated Questions", level=1)
    
    wrapped_text = ""
    for line in response_text.splitlines():
        wrapped_lines = textwrap.wrap(line, width=80)
        wrapped_text += "\n".join(wrapped_lines) + "\n"
    
    doc.add_paragraph(wrapped_text)
    doc.save(docx_filename)
    
    return docx_filename

def generate_txt(response_text):
    output_directory = "output"
    os.makedirs(output_directory, exist_ok=True)
    txt_filename = os.path.join(output_directory, "Generated_Questions.txt")
    
    with open(txt_filename, "w") as f:
        f.write(response_text)
    
    return txt_filename


def generate_questions_with_format(pdf_file, taxonomy_levels, question_type, learning_level, custom_prompt, number_of_questions, download_format, progress=gr.Progress(track_tqdm=True)):
    prompt, result, _ = generate_questions(pdf_file, taxonomy_levels, question_type, learning_level, custom_prompt, number_of_questions, progress)
    
    if download_format == "PDF":
        file_path = generate_pdf(result)
    elif download_format == "DOCX":
        file_path = generate_docx(result)
    elif download_format == "TXT":
        file_path = generate_txt(result)
    
    return prompt, result, file_path

def toggle_custom_prompt(custom_prompt_toggle):
    return gr.update(visible=custom_prompt_toggle)

css_style = """
    .gradio-container {
        font-family: 'Poppins', sans-serif;
        background-image: url('https://images.unsplash.com/photo-1614851099511-773084f6911d?fm=jpg&q=60&w=3000&ixlib=rb-4.0.3&ixid=M3wxMjA3fDB8MHxjb2xsZWN0aW9uLXBhZ2V8MTR8akVwQ3BoQlpnMDB8fGVufDB8fHx8fA%3D%3D');
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        padding: 20px;
        color: white;
    }

    .gr-textbox, .gr-file, .gr-checkbox-group, .gr-dropdown, .gr-button {
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
        border-radius: 10px;
        border: none;
        margin-bottom: 10px;
        background-color: rgba(255, 255, 255, 0.8);
        transition: all 0.3s ease; /* Smooth transition for all elements */
    }

    .gr-button {
        background-color: #4CAF50;
        color: white;
        border-radius: 50px;
        padding: 10px 20px;
        animation: buttonIn 0.5s ease-in; /* Button animation on load */
    }

    .gr-button:hover {
        background-color: #45a049;
        transform: translateY(-2px) scale(1.05); /* Scale up on hover */
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2); /* Enhanced shadow on hover */
    }

    .gr-checkbox-group label {
        font-weight: bold;
        color: #333;
    }

    .gr-textbox textarea, .gr-textbox input {
        font-size: 14px;
        padding: 10px;
    }

    .gr-progress {
        background-color: #4CAF50;
        color: white;
    }

    /* Micro-animation for button */
    @keyframes buttonIn {
        from {
            opacity: 0;
            transform: translateY(10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Micro-animation for textbox and dropdown */
    .gr-textbox, .gr-dropdown {
        animation: fadeIn 0.5s ease-in;
    }

    @keyframes fadeIn {
        from {
            opacity: 0;
            transform: translateY(10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Slide-in effect for the generated prompt and questions */
    .generated-output {
        animation: slideIn 0.5s ease-out;
    }

    @keyframes slideIn {
        from {
            transform: translateX(-20px);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
"""
   

with gr.Blocks(css=css_style) as app:
    title = gr.Markdown("<h1 style='text-align: center; color: white; font-size: 36px; font-weight: bold; text-shadow: 2px 2px 8px rgba(0, 0, 0, 1.7);'> MultilevelQGen </h1>")
    instructions = gr.Markdown("""
    ### Instructions:
    1. **Upload your PDF**: Use the file input to upload your PDF document.
    2. **Select Bloom's Taxonomy Levels**: Choose the levels from Bloom's Taxonomy that the generated questions should cover. This helps in assessing different cognitive skills.
    3. **Select Question Type**: Choose the type of questions you wish to generate (e.g., Objective, Subjective, Problem-Solving).
    4. **Select Learning Level**: Choose the target learning level for the questions (Beginner, Intermediate, Advanced).
    5. **Enable Custom Prompt (optional)**: If you want to customize the questions further, toggle this option and enter your prompt.
    6. **Select Number of Questions**: Use the slider to choose how many questions you want to generate (1 to 50).
    7. **Select Download Format**: Choose the format in which you want to download the questions (PDF, DOCX, TXT).
    8. **Generate Questions**: Click the 'Generate Questions' button to create your questions.
    9. **Preview and Download**: View the generated questions and download them in your preferred format.
    """)

    with gr.Row():
        with gr.Column():
            pdf_input = gr.File(label="Upload PDF", type="filepath")
            pdf_preview = gr.Textbox(label="🔍 PDF Preview", lines=5, interactive=False)
            
            taxonomy_input = gr.CheckboxGroup(label="Select Taxonomy Levels", choices=["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"])
            question_type_input = gr.Dropdown(label="📝 Select Question Type", choices=["Objective", "Subjective", "Problem-Solving"], value="multiple-choice")
            learning_level_input = gr.Dropdown(label="🎓 Select Learning Level", choices=["Beginner", "Intermediate", "Advanced"], value="Intermediate")
            
            custom_prompt_toggle = gr.Checkbox(label="Enable Custom Prompt", value=False)
            custom_prompt_input = gr.Textbox(label="Enter your custom prompt", lines=2, visible=False)
            custom_prompt_toggle.change(toggle_custom_prompt, inputs=custom_prompt_toggle, outputs=custom_prompt_input)

            question_type_slider = gr.Slider(label="Number of Questions", minimum=1, maximum=50, step=1, value=10)
            download_format_input = gr.Dropdown(label="📥 Select Download Format", choices=["PDF", "DOCX", "TXT"], value="PDF")
            submit_btn = gr.Button("Generate Questions 🚀")
            progress_bar = gr.Progress(track_tqdm=True)

        with gr.Column():
            generated_prompt_output = gr.Textbox(label="🔧 Generated Prompt", lines=4, interactive=False, elem_id="generated-prompt")
            output_text = gr.Textbox(label="📝 Generated Questions", lines=10, interactive=False, elem_id="generated-questions", elem_classes="generated-output")  # Changed css_classes to elem_classes
            download_link = gr.File(label="Download File 📄", interactive=False)
            error_display = gr.Textbox(label="⚠️ Errors", lines=2, interactive=False, visible=False)

    pdf_input.change(extract_pdf_preview, inputs=pdf_input, outputs=pdf_preview)

    submit_btn.click(
        generate_questions_with_format, 
        inputs=[pdf_input, taxonomy_input, question_type_input, learning_level_input, custom_prompt_input, question_type_slider, download_format_input], 
        outputs=[generated_prompt_output, output_text, download_link]
    )

app.launch(server_name="127.0.0.1", server_port=7862)
app.launch(share=True)
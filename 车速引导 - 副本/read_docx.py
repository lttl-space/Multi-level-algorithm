
import docx
import sys

def read_docx(file_path):
    try:
        doc = docx.Document(file_path)
        full_text = []
        for para in doc.paragraphs:
            full_text.append(para.text)
        return '\n'.join(full_text)
    except Exception as e:
        return f"Error reading file: {e}"

if __name__ == "__main__":
    file_path = "d:\\PycharmProjects\\2026.01\\车速引导 - 最终\\车速引导 - 副本\\协议调用.docx"
    print(read_docx(file_path))

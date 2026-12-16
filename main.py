from src.utils.pdf_reader import read_research_paper

paper = read_research_paper("data/papers/research.pdf")

print("TITLE:", paper["title"])
print("AUTHOR:", paper["author"])
print("TOTAL PAGES:", paper["total_pages"])

print("\nFIRST PAGE CONTENT:\n")

print(paper["pages"][0]["content"])
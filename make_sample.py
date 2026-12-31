import fitz
PAGES = [
 "A Synthetic Study of Crop Disease Detection\nAbstract\nThis fictional paper addresses late detection of tomato leaf disease. The objective is a lightweight classifier.\n1. Introduction\nManual inspection is slow and error prone.",
 "2. Methodology\nWe fine-tune MobileNetV2 and compare it with a Support Vector Machine.\n3. Dataset\nThe synthetic LeafSet dataset has 4,000 images in four classes.\nEvaluation\nMetrics are accuracy and F1 score.",
 "4. Results\nMobileNetV2 reached 91.2 percent accuracy and the SVM reached 78.4 percent.\n5. Limitations\nImages were taken under controlled lighting only.\n6. Conclusion and Future Work\nFuture work will test field images."]
doc = fitz.open()
for text in PAGES:
    doc.new_page().insert_textbox(fitz.Rect(50, 50, 545, 790), text, fontsize=12)
doc.save("data/sample_paper.pdf")

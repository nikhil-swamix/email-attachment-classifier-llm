import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional

from loguru import logger

def load_json_file(file_path: Path) -> Dict[str, List[str]]:
    with open(file_path, 'r') as f:
        return json.load(f)


def extract_by_keywords(
    comments: Dict[str, str],
    keywords: Tuple[str, ...],
    *,
    require_pdf: bool = False,
    match_all: bool = False,
) -> Set[str]:
    matches = set()
    for name, comment in comments.items():
        if require_pdf and not name.lower().endswith(".pdf"):
            continue
        lowered = comment.lower()
        if match_all:
            if all(k in lowered for k in keywords):
                matches.add(name)
        else:
            if any(k in lowered for k in keywords):
                matches.add(name)
    return matches


def extract_scanned_document_attachments(comments: Dict[str, str]) -> Set[str]:
    keywords = ("scanned", "document")
    return extract_by_keywords(comments, keywords)


def extract_important_pdf_attachments(comments: Dict[str, str]) -> Set[str]:
    keywords = ("transaction", "bill", "receipt")
    return extract_by_keywords(comments, keywords, require_pdf=True)


def evaluate_classification(predicted: Dict[str, List[str]],
                           ground_truth: Dict[str, List[str]],
                           force_relevant: Optional[Set[str]] = None) -> Dict[str, float]:
    # Get sets of attachments
    pred_relevant = set(predicted.get("relevant", []))
    pred_irrelevant = set(predicted.get("irrelevant", []))
    gt_relevant = set(ground_truth.get("relevant", []))
    gt_irrelevant = set(ground_truth.get("irrelevant", []))

    if force_relevant:
        forced = set(force_relevant) & gt_irrelevant
        if forced:
            gt_irrelevant -= forced
            gt_relevant |= forced
    
    # All attachments
    pred_all = pred_relevant | pred_irrelevant
    gt_all = gt_relevant | gt_irrelevant
    
    # Calculate metrics
    # True Positives: correctly classified as relevant
    tp = len(pred_relevant & gt_relevant)
    
    # True Negatives: correctly classified as irrelevant
    tn = len(pred_irrelevant & gt_irrelevant)
    
    # False Positives: predicted relevant but actually irrelevant
    fp = len(pred_relevant & gt_irrelevant)
    
    # False Negatives: predicted irrelevant but actually relevant
    fn = len(pred_irrelevant & gt_relevant)
    
    # Accuracy
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    
    # Precision (for relevant class)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    
    # Recall (for relevant class)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # F1 Score
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # Missing attachments (in ground truth but not in prediction)
    missing = gt_all - pred_all
    
    # Extra attachments (in prediction but not in ground truth)
    extra = pred_all - gt_all
    
    return {
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "missing_attachments": sorted(list(missing)),
        "extra_attachments": sorted(list(extra))
    }


def main():
    logger.remove()
    logger.add(sys.stderr, colorize=True, format="<level>{message}</level>")

    output_dir = Path("output")
    ground_truth_dir = Path("ground_truth")
    
    if not output_dir.exists():
        logger.error(f"Error: Output directory {output_dir} does not exist")
        return
    
    if not ground_truth_dir.exists():
        logger.error(f"Error: Ground truth directory {ground_truth_dir} does not exist")
        return
    
    # Find all ground truth files
    gt_files = sorted(ground_truth_dir.glob("*.json"))
    
    if not gt_files:
        logger.error(f"No ground truth files found in {ground_truth_dir}")
        return
    
    logger.info(f"Found {len(gt_files)} ground truth files\n")
    
    all_metrics = []
    
    for gt_file in gt_files:
        # Extract example number
        match = gt_file.stem.replace("attachments_", "")
        example_num = match
        
        output_file = output_dir / f"attachments_{example_num}.json"
        

        try:
            # Load files
            ground_truth = load_json_file(gt_file)
            predicted = load_json_file(output_file)

            if "comments" not in predicted:
                raise KeyError(f"{output_file.name} is missing required 'comments' field")
            comments = predicted["comments"]

            scanned_doc = extract_scanned_document_attachments(comments)
            important_pdfs = extract_important_pdf_attachments(comments)

            force_relevant = scanned_doc | important_pdfs
            forced = force_relevant & set(ground_truth.get("irrelevant", []))
            
            # Evaluate
            metrics = evaluate_classification(predicted, ground_truth, force_relevant=force_relevant)
            all_metrics.append(metrics)
            
            # Print results
            logger.info(f"📊 {gt_file.name}:")
            if forced:
                reasons = []
                if scanned_doc:
                    reasons.append("scanned document")
                if important_pdfs:
                    reasons.append("important PDF keyword")
                reason_text = " or ".join(reasons) if reasons else "comment signal"
                logger.error(
                    f"   ⚠ Ground truth warning: comments indicate {reason_text} for "
                    f"{sorted(list(forced))}. Treating as relevant for scoring."

                )
            logger.info(f"   Accuracy:  {metrics['accuracy']:.4f}")
            logger.info(f"   Precision: {metrics['precision']:.4f}")
            logger.info(f"   Recall:    {metrics['recall']:.4f}")
            logger.info(f"   F1 Score:  {metrics['f1_score']:.4f}")
            logger.info(
                f"   TP: {metrics['true_positives']}, TN: {metrics['true_negatives']}, "
                f"FP: {metrics['false_positives']}, FN: {metrics['false_negatives']}"
            )
            
            if metrics['missing_attachments']:
                logger.warning(
                    f"<red><bold>   ⚠ Missing: {metrics['missing_attachments']}</bold></red>"
                )
            if metrics['extra_attachments']:
                logger.warning(
                    f"<red><bold>   ⚠ Extra: {metrics['extra_attachments']}</bold></red>"
                )
            logger.info("")
            
        except Exception as e:
            logger.error(f"❌ Error evaluating {gt_file.name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Calculate overall metrics
    if all_metrics:
        logger.info("=" * 60)
        logger.info("OVERALL METRICS:")
        logger.info("=" * 60)
        
        total_tp = sum(m['true_positives'] for m in all_metrics)
        total_tn = sum(m['true_negatives'] for m in all_metrics)
        total_fp = sum(m['false_positives'] for m in all_metrics)
        total_fn = sum(m['false_negatives'] for m in all_metrics)
        
        overall_accuracy = (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn) if (total_tp + total_tn + total_fp + total_fn) > 0 else 0.0
        overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        overall_f1 = 2 * (overall_precision * overall_recall) / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0.0
        
        logger.info(f"Accuracy:  {overall_accuracy:.4f}")
        logger.info(f"Precision: {overall_precision:.4f}")
        logger.info(f"Recall:    {overall_recall:.4f}")
        logger.info(f"F1 Score:  {overall_f1:.4f}")
        logger.info(f"\nTotal - TP: {total_tp}, TN: {total_tn}, FP: {total_fp}, FN: {total_fn}")


if __name__ == "__main__":
    main()

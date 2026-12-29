"""Binary wildfire forecasting evaluation; compatible with Group 8 U-Nets.

Model returns raw logits (B,1,H,W); target (B,H,W): -1 ignored, 0/1.
Metrics pool valid pixels (micro), not patch-wise averages.
"""
import numpy as np
import torch
from tqdm.auto import tqdm
from sklearn.metrics import (classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, jaccard_score,
    average_precision_score, roc_auc_score, precision_recall_curve)
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import pandas as pd


def metrics_from_arrays(y_true, y_prob, threshold=0.5):
    """Calculate metrics for aligned, flattened valid pixels."""
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    if y_true.shape != y_prob.shape or not len(y_true):
        raise ValueError("Targets and probabilities must have equal, nonzero length.")
    if not np.isin(y_true, [0,1]).all() or not np.isfinite(y_prob).all() or np.any((y_prob < 0)|(y_prob > 1)):
        raise ValueError("Expected binary labels and finite probabilities in [0,1].")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0,1].")
    pred = (y_prob >= threshold).astype(np.uint8)
    cm = confusion_matrix(y_true, pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    n_pos, n_neg = tp+fn, tn+fp
    both = bool(n_pos and n_neg)
    return {
        "ap": average_precision_score(y_true,y_prob) if both else np.nan,
        "roc_auc": roc_auc_score(y_true,y_prob) if both else np.nan,
        "precision": precision_score(y_true,pred,zero_division=0),
        "recall": recall_score(y_true,pred,zero_division=0),
        "f1": f1_score(y_true,pred,zero_division=0),
        "iou": jaccard_score(y_true,pred,zero_division=0),
        "accuracy": (tp+tn)/cm.sum(),
        "balanced_accuracy": ((tp/n_pos)+(tn/n_neg))/2 if both else np.nan,
        "prevalence": n_pos/cm.sum(),
        "n_valid": int(cm.sum()),
        "n_fire": int(n_pos),
        "threshold": float(threshold),
        "confusion_matrix": cm,
        "classification_report": classification_report(y_true,pred,labels=[0,1],
            target_names=["Not burned","Burned"],zero_division=0),
    }


def optimal_f1_threshold(y_true, y_prob):
    """Find F1-optimal threshold on VALIDATION predictions, never test."""
    if np.unique(y_true).size != 2:
        raise ValueError("Validation threshold selection needs both classes.")
    p,r,t = precision_recall_curve(y_true,y_prob)
    f1 = np.divide(2*p[:-1]*r[:-1],p[:-1]+r[:-1],
                   out=np.zeros_like(t,dtype=float),where=(p[:-1]+r[:-1])>0)
    return float(t[np.argmax(f1)])


@torch.no_grad()
def collect_predictions(model, dataloader, device, ignore_index=-1, region_masks=None):
    """Return pooled score/label vectors per region for a sequential dataloader.

    Optional region_masks: dict[str, array-like (N,H,W)] of boolean pixel masks,
    in EXACT dataset order. Requires nonshuffled, non-dropping loader.
    Global always includes all valid pixels. Ignores y == ignore_index.
    """
    from torch.utils.data import SequentialSampler
    if region_masks is not None and (not isinstance(dataloader.sampler, SequentialSampler) or dataloader.drop_last):
        raise ValueError("Regional evaluation requires sequential loader, drop_last=False.")
    region_masks = {} if region_masks is None else region_masks
    if "Global" in region_masks:
        raise ValueError("Global is reserved.")
    for name, mask in region_masks.items():
        if len(mask) != len(dataloader.dataset):
            raise ValueError(f"Mask length mismatch for {name}")
    buckets = {n: ([],[]) for n in ["Global",*region_masks]}
    model.to(device).eval()
    offset = 0
    for x,y in tqdm(dataloader, desc="Evaluating", leave=False):
        y = y.cpu().numpy()
        logits = model(x.to(device))
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError(f"Expected (B,1,H,W), got {tuple(logits.shape)}")
        prob = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        if prob.shape != y.shape:
            raise ValueError(f"Prediction/target shape mismatch: {prob.shape}, {y.shape}")
        valid = y != ignore_index
        if not np.isin(y[valid],[0,1]).all():
            raise ValueError("Unexpected target label.")
        for name,(labels,scores) in buckets.items():
            mask = valid if name == "Global" else valid & np.asarray(region_masks[name][offset:offset+len(y)],dtype=bool)
            labels.append(y[mask].astype(np.uint8))
            scores.append(prob[mask].astype(np.float32))
        offset += len(y)
    result = {}
    for name,(labels,scores) in buckets.items():
        if not labels:
            raise ValueError("Empty dataloader.")
        result[name] = (np.concatenate(labels),np.concatenate(scores))
    return result


def quanti_eval(model, dataloader, device, threshold=0.5, ignore_index=-1):
    y_true,y_prob = collect_predictions(model,dataloader,device,ignore_index)["Global"]
    result = metrics_from_arrays(y_true,y_prob,threshold)
    return result,(y_prob>=threshold).astype(np.uint8),y_true,y_prob


def summarize_predictions(vectors, threshold=0.5):
    """Report all regions; no-valid-pixel regions are explicitly undefined."""
    rows=[]
    for region,(labels,probs) in vectors.items():
        if not len(labels):
            rows.append({"Region":region,"n_valid":0,"n_fire":0,"ap":np.nan})
            continue
        m=metrics_from_arrays(labels,probs,threshold)
        rows.append({"Region":region,**{k:v for k,v in m.items() if np.isscalar(v) and not isinstance(v,str)}})
    return pd.DataFrame(rows).set_index("Region")


def plot_pr_curves(vectors_by_model, region="Global"):
    fig,ax=plt.subplots(figsize=(6,5))
    baseline=None
    for name,vectors in vectors_by_model.items():
        y,p=vectors[region]
        if np.unique(y).size!=2: continue
        precision,recall,_=precision_recall_curve(y,p)
        ap=average_precision_score(y,p)
        ax.plot(recall,precision,label=f"{name} (AP={ap:.3f})")
        baseline=y.mean()
    if baseline is not None:
        ax.axhline(baseline,color="gray",linestyle="--",label=f"Prevalence ({baseline:.3f})")
    ax.set(xlabel="Recall",ylabel="Precision",title=f"Precision-recall – {region}",xlim=(0,1),ylim=(0,1.02))
    ax.legend(fontsize=8); fig.tight_layout()
    return fig


def compare_models(models, dataloader, device, threshold=0.5, region_masks=None):
    """Dictionary name -> model, same loader and threshold for every model."""
    frames=[]; vectors={}
    for name,model in models.items():
        v=collect_predictions(model,dataloader,device,region_masks=region_masks)
        vectors[name]=v
        df=summarize_predictions(v,threshold).reset_index()
        df.insert(0,"Model",name); frames.append(df)
    if not frames: raise ValueError("No models supplied.")
    return pd.concat(frames,ignore_index=True).set_index(["Model","Region"]),vectors


def print_quanti_results(results):
    for k in ["ap","roc_auc","precision","recall","f1","iou","balanced_accuracy","accuracy","prevalence"]:
        print(f"{k:20s} {results[k]:.4f}")
    print(results["classification_report"])
    print("Confusion matrix (rows actual, columns predicted):")
    print(results["confusion_matrix"])


@torch.no_grad()
def quali_eval(dataset, model, indices, device,
               threshold=0.5, input_channel=2):

    model.eval()
    model.to(device)

    channel_names = [
        "lst_day", "mslp", "ndvi", "pop_dens",
        "rel_hum", "ssrd", "sst", "swvl1",
        "t2m_mean", "tp", "vpd", "ws10"
    ]

    channel_name = channel_names[input_channel]

    for idx in indices:

        # Load one sample
        x, y = dataset[idx]

        # Predict
        logits = model(x.unsqueeze(0).to(device))
        probabilities = torch.sigmoid(logits)[0, 0].cpu().numpy()

        predictions = (probabilities >= threshold).astype(int)

        # Convert target to numpy
        y_true = y.numpy()

        # Ignore invalid pixels
        valid = y_true != -1

        # Prepare masked arrays for display
        ground_truth = np.ma.masked_where(~valid, y_true)
        prediction = np.ma.masked_where(~valid, predictions)
        probability_map = np.ma.masked_where(~valid, probabilities)

        # Error classification:
        # 0 = True Negative
        # 1 = True Positive
        # 2 = False Positive
        # 3 = False Negative
        # 4 = Invalid pixel

        errors = np.full(y_true.shape, 4)

        errors[valid & (y_true == 0) & (predictions == 0)] = 0
        errors[valid & (y_true == 1) & (predictions == 1)] = 1
        errors[valid & (y_true == 0) & (predictions == 1)] = 2
        errors[valid & (y_true == 1) & (predictions == 0)] = 3

        # Create figure
        fig, axs = plt.subplots(1, 5, figsize=(19, 4))

        # 1. Input variable
        im0 = axs[0].imshow(x[input_channel].numpy(), cmap="viridis")
        axs[0].set_title(f"Input: {channel_name}\n(normalised)")
        plt.colorbar(im0, ax=axs[0], fraction=0.046)

        # 2. Ground truth
        axs[1].imshow(ground_truth, cmap="RdYlGn", vmin=0, vmax=1)
        axs[1].set_title("Ground truth")

        # 3. Prediction
        axs[2].imshow(prediction, cmap="RdYlGn", vmin=0, vmax=1)
        axs[2].set_title(f"Prediction\n(threshold={threshold})")

        # 4. Probability map
        im3 = axs[3].imshow(probability_map, cmap="viridis",
                            vmin=0, vmax=1)
        axs[3].set_title("Fire probability")
        plt.colorbar(im3, ax=axs[3], fraction=0.046)

        # 5. Error map
        error_cmap = ListedColormap([
            "yellow",       # True Negative
            "green",       # True Positive
            "red",         # False Positive
            "blue",        # False Negative
            "gray"         # Invalid
        ])

        norm = BoundaryNorm(np.arange(-0.5, 5.5, 1), error_cmap.N)

        axs[4].imshow(errors, cmap=error_cmap, norm=norm)
        axs[4].set_title("Prediction errors")
        from matplotlib.patches import Patch
        axs[4].legend(handles=[Patch(facecolor=c, edgecolor="black", label=l)
                              for c,l in zip(["yellow","green","red","blue","gray"],
                                              ["TN","TP","FP","FN","Ignored"])],
                      loc="upper center", bbox_to_anchor=(0.5,-0.02), ncol=2, fontsize=8)

        # Titles and formatting
        for ax in axs:
            ax.axis("off")

        fig.suptitle(f"Patch {idx}", fontsize=14)
        plt.tight_layout()
        plt.show()    



def build_region_masks(mapping, dataset, mask_type="continent"):
    """
    Build geographical pixel masks for regional evaluation.

    Parameters
    ----------
    mapping : pandas DataFrame
        CSV mapping containing rel_path and geographical columns.
    dataset : Dataset
        Dataset in the same order as the mapping.
    mask_type : str
        One of: "continent", "country", "subregion".

    Returns
    -------
    dict
        Dictionary mapping region names to boolean masks (N, H, W).
    """

    # Select the geographical column
    available_types = {
        "continent": "continent",
        "country": "country",
        "subregion": "subregion"
    }

    if mask_type not in available_types:
        raise ValueError(
            f"Unknown mask_type '{mask_type}'. "
            f"Choose from {list(available_types)}."
        )

    column = available_types[mask_type]

    if column not in mapping.columns:
        raise ValueError(f"Column '{column}' not found in mapping.")

    # Check dataset and mapping lengths
    if len(mapping) != len(dataset):
        raise ValueError(
            f"Length mismatch: mapping has {len(mapping)} rows, "
            f"dataset has {len(dataset)} samples."
        )

    # Check exact file ordering
    csv_paths = mapping["rel_path"].astype(str).tolist()
    dataset_paths = [str(path) for path in dataset.data]

    if csv_paths != dataset_paths:
        for i, (csv_path, dataset_path) in enumerate(
            zip(csv_paths, dataset_paths)
        ):
            if csv_path != dataset_path:
                raise ValueError(
                    f"File order mismatch at index {i}: "
                    f"CSV='{csv_path}', dataset='{dataset_path}'"
                )

        raise ValueError("CSV and dataset file ordering does not match.")

    # Get spatial dimensions from one dataset sample
    _, target = dataset[0]
    height, width = target.shape

    # Create one mask per geographical region
    region_masks = {}

    for region in mapping[column].dropna().unique():

        tile_mask = mapping[column].to_numpy() == region

        pixel_mask = np.broadcast_to(
            tile_mask[:, None, None],
            (len(dataset), height, width)
        )

        region_masks[region] = pixel_mask

    print(f"Created {len(region_masks)} {mask_type} masks.")
    print(f"Unclassified tiles: {mapping[column].isna().sum()}")

    return region_masks


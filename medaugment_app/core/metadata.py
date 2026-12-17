"""
Authoritative MedMNIST+ v2 (64x64) clinical metadata, class descriptions,
modality info, and model registry definitions (100% English).
"""

from typing import Dict, Any, List

SPOTLIGHT_DATASETS: List[str] = [
    "pathmnist",
    "dermamnist",
    "octmnist",
    "pneumoniamnist",
]

ALL_DATASETS: List[str] = [
    "pathmnist",
    "dermamnist",
    "octmnist",
    "pneumoniamnist",
    "bloodmnist",
    "breastmnist",
    "organamnist",
    "organcmnist",
    "organsmnist",
    "retinamnist",
    "tissuemnist",
]

# Registered generative models (ordered B0..E14 for dropdowns and benchmark charts)
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "g1_fm": {
        "display_name": "G1 — Conditional GAN (Baseline)",
        "short_name": "G1 (cGAN)",
        "benchmark_condition": "G1",
        "owner": "Phuong (G1)",
        "family": "Conditional GAN",
        "supports_live_gen": False,
        "color": "#7C3AED",
        "description": "Phuong's Conditional GAN baseline reported across all 11 MedMNIST+ datasets.",
    },
    "g2_cdcgan": {
        "display_name": "G2 — Conditional DCGAN",
        "short_name": "G2 (cDCGAN)",
        "benchmark_condition": "G2",
        "owner": "Quyet (G2)",
        "family": "Conditional GAN (cDCGAN)",
        "supports_live_gen": False,
        "color": "#D97706",
        "description": "Class-conditional Deep Convolutional GAN trained on MedMNIST+ 64x64 (seed 42 evaluation).",
    },
    "g3_v1": {
        "display_name": "G3_v1 — Classical ACGAN (Baseline Generator)",
        "short_name": "G3_v1 (ACGAN)",
        "benchmark_condition": "G3",
        "owner": "Quyen (G3)",
        "family": "Conditional GAN (ACGAN)",
        "supports_live_gen": False,
        "color": "#64748B",
        "description": (
            "Baseline 64x64 ACGAN with SpectralNorm on Discriminator, EMA on Generator, "
            "Class-Balanced Sampler, and Mode-Seeking regularization (MSGAN)."
        ),
    },
    "g3_v5": {
        "display_name": "G3_v5 — ReACGAN v5 + Geodesic SLERP (Champion)",
        "short_name": "G3_v5 (ReACGAN v5)",
        "benchmark_condition": "G3_v5",
        "owner": "Quyen (G3)",
        "family": "Conditional GAN (ReACGAN)",
        "supports_live_gen": True,
        "color": "#0F766E",
        "description": (
            "Clean ReACGAN (ResUp-Bilinear, Conditional BatchNorm, SpectralNorm with fixed SN-EMA, "
            "Hinge + D2D-CE hypersphere loss, Channel-Aware Medical DiffAugment) paired with "
            "100% train-only Joint Perceptual Inversion, Geodesic SLERP-SMOTE, and Zero-Label-Noise Diverse Selection."
        ),
    },
    "g4_cddpm": {
        "display_name": "G4 — Conditional DDPM (Diffusion Model)",
        "short_name": "G4 (cDDPM)",
        "benchmark_condition": "G4_cDDPM",
        "owner": "Quang (G4)",
        "family": "Diffusion (cDDPM)",
        "supports_live_gen": False,
        "color": "#2563EB",
        "description": (
            "Class-conditional Denoising Diffusion Probabilistic Model trained on MedMNIST+ 64x64. "
            "Excels in global mode coverage and AUROC (0.9429 avg across 11 datasets)."
        ),
    },
    "e12_flow": {
        "display_name": "E12 — Pixel Flow Matching",
        "short_name": "E12 (Flow)",
        "benchmark_condition": "E12",
        "owner": "Phuong (Flow)",
        "family": "Pixel Flow Matching",
        "supports_live_gen": False,
        "color": "#0284C7",
        "description": "Pixel-space Flow Matching U-Net achieving highest 11-dataset unweighted mean Macro-F1 (0.7588).",
    },
    "e14_flow_adv": {
        "display_name": "E14 — Pixel Flow Matching + Adv & Class Loss",
        "short_name": "E14 (Flow+Adv)",
        "benchmark_condition": "E14",
        "owner": "Phuong (Flow+Adv)",
        "family": "Adversarial Flow Matching",
        "supports_live_gen": False,
        "color": "#DB2777",
        "description": "Pixel-space Flow Matching with adversarial and auxiliary class losses; #1 on DermaMNIST (0.5792) and OCTMNIST (0.8308).",
    },
}

CLASSIFIER_REGISTRY: Dict[str, Dict[str, Any]] = {
    "B0": {
        "display_name": "B0 — Real-Only ResNet-18 (Standard CE)",
        "short_name": "B0 (Real-Only)",
        "color": "#475569",
        "description": "ResNet-18 64x64 trained strictly on unmodified real training data with standard Cross-Entropy.",
    },
    "B1": {
        "display_name": "B1 — Class-Weighted ResNet-18",
        "short_name": "B1 (Class-Wt)",
        "color": "#94A3B8",
        "description": "ResNet-18 64x64 trained on real data with inverse-frequency class-weighted Cross-Entropy.",
    },
    "B2": {
        "display_name": "B2 — Random Oversampling ResNet-18",
        "short_name": "B2 (Oversample)",
        "color": "#EA580C",
        "description": "ResNet-18 64x64 trained on real data + random oversampling matching the exact synthetic quota.",
    },
    "G3_v5": {
        "display_name": "G3_v5 — ReACGAN v5 Augmented ResNet-18",
        "short_name": "G3_v5 (ReACGAN v5)",
        "color": "#0F766E",
        "description": "ResNet-18 64x64 trained on real data + synthetic minority images generated by ReACGAN v5 + Geodesic SLERP.",
    },
    "G3": {
        "display_name": "G3_v1 — Classical ACGAN Augmented ResNet-18",
        "short_name": "G3_v1 (ACGAN)",
        "color": "#64748B",
        "description": "ResNet-18 64x64 trained on real data + synthetic minority images generated by baseline ACGAN.",
    },
    "G2": {
        "display_name": "G2 — Conditional DCGAN Augmented ResNet-18",
        "short_name": "G2 (cDCGAN)",
        "color": "#D97706",
        "description": "ResNet-18 64x64 trained on real data + synthetic minority images generated by Conditional DCGAN (seed 42).",
    },
    "G4_cDDPM": {
        "display_name": "G4 — cDDPM Augmented ResNet-18",
        "short_name": "G4 (cDDPM)",
        "color": "#2563EB",
        "description": "ResNet-18 64x64 trained on real data + synthetic minority images generated by Conditional DDPM.",
    },
    "G1": {
        "display_name": "G1 — Conditional GAN Augmented ResNet-18",
        "short_name": "G1 (cGAN)",
        "color": "#7C3AED",
        "description": "ResNet-18 64x64 trained with Phuong's Conditional GAN synthetic samples.",
    },
    "E12": {
        "display_name": "E12 — Pixel Flow Matching Augmented ResNet-18",
        "short_name": "E12 (Flow)",
        "color": "#0284C7",
        "description": "ResNet-18 64x64 trained with Phuong's Pixel Flow Matching synthetic samples.",
    },
    "E14": {
        "display_name": "E14 — Pixel Flow Matching + Adv/Class Augmented ResNet-18",
        "short_name": "E14 (Flow+Adv)",
        "color": "#DB2777",
        "description": "ResNet-18 64x64 trained with Phuong's Adversarial + Auxiliary-Class Pixel Flow Matching.",
    },
}

_ORGAN_CLASSES: Dict[int, Dict[str, str]] = {
    0: {"name": "Bladder", "desc": "Urinary bladder cross-section in abdominal CT imaging."},
    1: {"name": "Femur-Left", "desc": "Left femoral head / proximal femur bone structure in CT."},
    2: {"name": "Femur-Right", "desc": "Right femoral head / proximal femur bone structure in CT."},
    3: {"name": "Heart", "desc": "Cardiac silhouette and chambers on lower thoracic/upper abdominal CT."},
    4: {"name": "Kidney-Left", "desc": "Left renal parenchyma and hilum structure."},
    5: {"name": "Kidney-Right", "desc": "Right renal parenchyma adjacent to the liver."},
    6: {"name": "Liver", "desc": "Hepatic parenchyma — largest solid abdominal organ."},
    7: {"name": "Lung-Left", "desc": "Left pulmonary base visible in upper abdominal CT slices."},
    8: {"name": "Lung-Right", "desc": "Right pulmonary base visible above the right hemidiaphragm."},
    9: {"name": "Pancreas", "desc": "Retroperitoneal pancreatic tissue; subtle contrast and smaller representation."},
    10: {"name": "Spleen", "desc": "Splenic parenchyma located in the left upper abdominal quadrant."},
}

DATASET_METADATA: Dict[str, Dict[str, Any]] = {
    "dermamnist": {
        "title": "DermaMNIST",
        "subtitle": "Multi-Source Dermatoscopic Skin Lesion Classification",
        "modality": "Dermatoscopy (RGB)",
        "anatomy": "Skin Lesions",
        "n_channels": 3,
        "n_classes": 7,
        "source": "HAM10000 (Tschandl et al., 2018)",
        "clinical_overview": (
            "Dermatoscopic images of 7 pigmented skin lesion categories derived from HAM10000. "
            "Exhibits severe long-tail class imbalance (58.7:1 ratio between melanocytic nevi and dermatofibroma), "
            "making rare malignant/benign lesion detection a canonical stress test for synthetic augmentation."
        ),
        "augmentation_insight": (
            "E14 (Pixel Flow + Adv) leads all 10 conditions at 0.5792 Macro-F1 (+6.68 pp vs B0, +4.06 pp vs B2); "
            "among GANs, G3_v5 raises Macro-F1 +3.46 pp and Minority F1 +9.33 pp over B0."
        ),
        "classes": {
            0: {
                "name": "Actinic Keratoses / IEC",
                "desc": "Pre-cancerous scaly patches and intraepithelial carcinoma (Bowen's disease) caused by UV damage. Rare minority class requiring early detection.",
            },
            1: {
                "name": "Basal Cell Carcinoma",
                "desc": "Common epithelial skin malignancy characterized by pearly borders and arborizing vessels.",
            },
            2: {
                "name": "Benign Keratosis-like Lesions",
                "desc": "Solar lentigines, seborrheic keratoses, and lichen-planus-like keratoses.",
            },
            3: {
                "name": "Dermatofibroma",
                "desc": "Benign fibrous dermal nodule with central white scar-like patch. Severest minority class (only 80 training images).",
            },
            4: {
                "name": "Melanoma",
                "desc": "High-risk malignant melanocytic tumor showing asymmetry, irregular pigment networks, and color variegation.",
            },
            5: {
                "name": "Melanocytic Nevi",
                "desc": "Benign pigmented moles forming the overwhelming majority class (4,693 training images).",
            },
            6: {
                "name": "Vascular Lesions",
                "desc": "Cherry angiomas, angiokeratomas, and pyogenic granulomas with red-purple lacunae. Rare minority class (99 training images).",
            },
        },
    },
    "octmnist": {
        "title": "OCTMNIST",
        "subtitle": "Retinal Optical Coherence Tomography (OCT)",
        "modality": "Retinal OCT (Grayscale)",
        "anatomy": "Retina / Macula",
        "n_channels": 1,
        "n_classes": 4,
        "source": "Kermany et al. (Cell, 2018)",
        "clinical_overview": (
            "Cross-sectional Optical Coherence Tomography scans of the human retina across 3 major sight-threatening pathologies "
            "and normal anatomy. Features delicate laminar retinal layers and strong train-to-test domain shift."
        ),
        "augmentation_insight": (
            "E14 leads at 0.8308 Macro-F1 (+14.58 pp vs B0, +4.90 pp vs B2), followed by E12 (0.8066) and B2 (0.7818); "
            "within ACGAN, G3_v5 lifts Macro-F1 by +7.33 pp over G3_v1."
        ),
        "classes": {
            0: {
                "name": "Choroidal Neovascularization (CNV)",
                "desc": "Abnormal neovascular membrane breaching Bruch's membrane with subretinal fluid accumulation.",
            },
            1: {
                "name": "Diabetic Macular Edema (DME)",
                "desc": "Intraretinal cystoid fluid pockets and macular thickening due to diabetic microangiopathy. Minority class.",
            },
            2: {
                "name": "Drusen",
                "desc": "Subtle extracellular deposits beneath the retinal pigment epithelium (early AMD hallmark). Hardest minority class due to micro-scale morphology.",
            },
            3: {
                "name": "Normal Retina",
                "desc": "Preserved foveal contour and intact, smoothly layered retinal architecture without fluid or deposits.",
            },
        },
    },
    "pathmnist": {
        "title": "PathMNIST",
        "subtitle": "Colon Pathology Histological Tissue Classification",
        "modality": "Histopathology H&E (RGB)",
        "anatomy": "Colorectal Tissue",
        "n_channels": 3,
        "n_classes": 9,
        "source": "NCT-CRC-HE-100K (Kather et al., 2019)",
        "clinical_overview": (
            "H&E-stained colorectal cancer histology patches spanning 9 distinct tissue phenotypes. "
            "Relatively mild class imbalance (1.63:1 ratio), testing whether synthetic textures preserve diagnostic cellular morphology."
        ),
        "augmentation_insight": (
            "Random Oversampling (B2) reaches #1 at 0.8789 (+2.48 pp vs B0), slightly edging E12 (0.8765), E14 (0.8733), "
            "and G4 cDDPM (0.8723); real-data resampling suffices under mild 1.63:1 imbalance."
        ),
        "classes": {
            0: {"name": "Adipose", "desc": "Empty-appearing polygonal fat cells with thin cytoplasmic rims. Minority class."},
            1: {"name": "Background", "desc": "Non-tissue glass slide background regions."},
            2: {"name": "Debris", "desc": "Necrotic cellular debris and non-viable tissue fragments."},
            3: {"name": "Lymphocytes", "desc": "Dense clusters of small dark round immune nuclei."},
            4: {"name": "Mucus", "desc": "Pale amorphous mucin pools secreted by colonic epithelium. Minority class."},
            5: {"name": "Smooth Muscle", "desc": "Elongated eosinophilic spindle-cell muscle bundles."},
            6: {"name": "Normal Colon Mucosa", "desc": "Organized crypt architecture with uniform goblet cells. Minority class."},
            7: {"name": "Cancer-Associated Stroma", "desc": "Reactive desmoplastic fibrous stroma surrounding tumor nests. Minority class."},
            8: {"name": "Colorectal Adenocarcinoma", "desc": "Disorganized hyperchromatic malignant glandular epithelium."},
        },
    },
    "pneumoniamnist": {
        "title": "PneumoniaMNIST",
        "subtitle": "Pediatric Chest X-Ray Pneumonia Screening",
        "modality": "Chest X-Ray (Grayscale)",
        "anatomy": "Thorax / Lungs",
        "n_channels": 1,
        "n_classes": 2,
        "source": "Kermany et al. (Cell, 2018)",
        "clinical_overview": (
            "Anterior-posterior pediatric chest radiographs distinguishing Normal lungs from viral/bacterial Pneumonia. "
            "Orientation-sensitive modality (flips disabled) with 2.88:1 majority-to-minority imbalance favoring Pneumonia."
        ),
        "augmentation_insight": (
            "Near-ceiling binary task: Real-Only B0 stays #1 overall (0.8845), ahead of G3_v5 (0.8804), G4 cDDPM (0.8785), "
            "G2 (0.8772), and E12 (0.8769); G3_v5 +1.47 pp over G3_v1."
        ),
        "classes": {
            0: {
                "name": "Normal",
                "desc": "Clear bilateral lung fields without focal consolidation or interstitial infiltrates. Minority class (1,214 real train images).",
            },
            1: {
                "name": "Pneumonia",
                "desc": "Pulmonary opacities, focal lobar consolidation, or diffuse interstitial infiltrates. Majority class (3,494 real train images).",
            },
        },
    },
    "bloodmnist": {
        "title": "BloodMNIST",
        "subtitle": "Peripheral Blood Cell Microscopy",
        "modality": "Blood Smear Microscopy (RGB)",
        "anatomy": "Peripheral Blood Cells",
        "n_channels": 3,
        "n_classes": 8,
        "source": "Acevedo et al. (2020)",
        "clinical_overview": (
            "Microscopic images of 8 normal peripheral blood cell types captured from healthy individuals. "
            "High visual separability where classifiers already exceed 97.5% Macro-F1."
        ),
        "augmentation_insight": (
            "Near-ceiling dataset: E12 reaches #1 overall (0.9841, +0.49 pp vs B0) followed by E14 (0.9827) and "
            "G4 cDDPM (0.9805), while G3_v5 preserves sharp cellular morphology (0.9770, AUROC 0.9990)."
        ),
        "classes": {
            0: {"name": "Basophil", "desc": "Granulocyte packed with dense dark purple basophilic granules. Minority class."},
            1: {"name": "Eosinophil", "desc": "Bilobed granulocyte with prominent reddish-orange eosinophilic granules."},
            2: {"name": "Erythroblast", "desc": "Nucleated red blood cell precursor with dense round nucleus. Minority class."},
            3: {"name": "Immature Granulocytes", "desc": "Myelocytes, metamyelocytes, and promyelocytes in myeloid maturation."},
            4: {"name": "Lymphocyte", "desc": "Small round mononuclear cell with high nuclear-to-cytoplasmic ratio. Minority class."},
            5: {"name": "Monocyte", "desc": "Large leukocyte with kidney-shaped nucleus and abundant gray-blue cytoplasm. Minority class."},
            6: {"name": "Neutrophil", "desc": "Multi-lobed phagocytic granulocyte; most abundant leukocyte class."},
            7: {"name": "Platelet", "desc": "Small anucleate thrombocyte fragments essential for hemostasis."},
        },
    },
    "breastmnist": {
        "title": "BreastMNIST",
        "subtitle": "Breast Ultrasound Lesion Classification",
        "modality": "Ultrasound (Grayscale)",
        "anatomy": "Breast Tissue",
        "n_channels": 1,
        "n_classes": 2,
        "source": "Al-Dhabyani et al. (2020)",
        "clinical_overview": (
            "Smallest 2D dataset in MedMNIST+ (546 real training images total), distinguishing Malignant tumors from "
            "Normal/Benign breast ultrasound scans amidst high acoustic speckle noise."
        ),
        "augmentation_insight": (
            "Due to tiny sample size (147 malignant train images), Diffusion (G4 cDDPM, 0.8426) generalizes better than GANs (G3_v5 0.7998)."
        ),
        "classes": {
            0: {"name": "Malignant", "desc": "Suspicious hypoechoic lesion with irregular margins and posterior acoustic shadowing. Minority class (147 train images)."},
            1: {"name": "Normal / Benign", "desc": "Homogeneous normal breast parenchyma or well-circumscribed benign fibroadenoma/cyst."},
        },
    },
    "organamnist": {
        "title": "OrganAMNIST",
        "subtitle": "Abdominal CT Organ Classification (Axial View)",
        "modality": "Abdominal CT — Axial (Grayscale)",
        "anatomy": "11 Abdominal Organs",
        "n_channels": 1,
        "n_classes": 11,
        "source": "LiTS Benchmark (Bilic et al., 2019)",
        "clinical_overview": (
            "2D axial slices cropped around 11 abdominal organs from 3D CT volumes. "
            "Strictly orientation-sensitive (left/right organ symmetry forbids horizontal flipping)."
        ),
        "augmentation_insight": (
            "B0 remains #1 on axial views (0.9427), closely followed by G4 cDDPM (0.9405), G2 (0.9383), and G3_v5 (0.9376) "
            "while preserving strict left/right anatomical orientation."
        ),
        "classes": _ORGAN_CLASSES,
    },
    "organcmnist": {
        "title": "OrganCMNIST",
        "subtitle": "Abdominal CT Organ Classification (Coronal View)",
        "modality": "Abdominal CT — Coronal (Grayscale)",
        "anatomy": "11 Abdominal Organs",
        "n_channels": 1,
        "n_classes": 11,
        "source": "LiTS Benchmark (Bilic et al., 2019)",
        "clinical_overview": (
            "2D coronal slices of 11 abdominal organs extracted from 3D CT scans. "
            "Tests anatomical consistency across multi-class minority organs (femurs, heart, lungs)."
        ),
        "augmentation_insight": (
            "G1 (0.9161, +0.83 pp vs B0) and G3_v1 (0.9135) lead coronal organ views, with G4 cDDPM (0.9082), "
            "E12 (0.9078), and G2 (0.9070) tracking closely around B0 (0.9078)."
        ),
        "classes": _ORGAN_CLASSES,
    },
    "organsmnist": {
        "title": "OrganSMNIST",
        "subtitle": "Abdominal CT Organ Classification (Sagittal View)",
        "modality": "Abdominal CT — Sagittal (Grayscale)",
        "anatomy": "11 Abdominal Organs",
        "n_channels": 1,
        "n_classes": 11,
        "source": "LiTS Benchmark (Bilic et al., 2019)",
        "clinical_overview": (
            "2D sagittal slices of 11 abdominal organs — the most challenging of the three CT views due to overlapping "
            "organ profiles along the lateral axis."
        ),
        "augmentation_insight": (
            "Real-Only B0 leads sagittal views (0.7634), followed by G1 (0.7551), E12 (0.7531), G2 (0.7520), "
            "and G4 cDDPM (0.7517); G3_v5 beats B2 (+0.79 pp) with low seed variance."
        ),
        "classes": _ORGAN_CLASSES,
    },
    "retinamnist": {
        "title": "RetinaMNIST",
        "subtitle": "Diabetic Retinopathy Fundus Grading",
        "modality": "Fundus Photography (RGB)",
        "anatomy": "Ocular Fundus",
        "n_channels": 3,
        "n_classes": 5,
        "source": "DeepDRiD Challenge (2020)",
        "clinical_overview": (
            "Color fundus photographs graded across 5 ordinal Diabetic Retinopathy severity levels (0–4). "
            "Extremely small dataset (1,080 train images; Proliferative DR has only 66 images) with micro-aneurysm details hard to resolve at 64x64."
        ),
        "augmentation_insight": (
            "Class-weighted B1 leads overall Macro-F1 (0.3670, +1.15 pp vs B0 0.3555); among generators, G3_v5 ranks highest "
            "(0.3472, +3.95 pp Minority F1 over B0), ahead of E12 (0.3443) and G2 (0.3346)."
        ),
        "classes": {
            0: {"name": "Grade 0 — No DR", "desc": "Normal fundus vasculature without diabetic retinopathy lesions."},
            1: {"name": "Grade 1 — Mild NPDR", "desc": "Presence of microaneurysms only. Minority class (128 train images)."},
            2: {"name": "Grade 2 — Moderate NPDR", "desc": "More than microaneurysms (hemorrhages, exudates) but less than severe NPDR."},
            3: {"name": "Grade 3 — Severe NPDR", "desc": "Extensive intraretinal hemorrhages, venous beading, or IRMA without neovascularization."},
            4: {"name": "Grade 4 — Proliferative DR", "desc": "Retinal neovascularization and/or vitreous hemorrhage. Rarest minority class (66 train images)."},
        },
    },
    "tissuemnist": {
        "title": "TissueMNIST",
        "subtitle": "Human Kidney Cortex Cell Microscopy",
        "modality": "Fluorescence Microscopy (Grayscale)",
        "anatomy": "Kidney Cortex Cells",
        "n_channels": 1,
        "n_classes": 8,
        "source": "BBBC051 (Woloshuk et al., 2021)",
        "clinical_overview": (
            "Grayscale microscopy images of 8 human kidney cortex cell phenotypes with subtle textural overlap "
            "and strong class imbalance (6.8:1 ratio)."
        ),
        "augmentation_insight": (
            "E12 reaches #1 overall (0.5250, +0.69 pp vs B2 0.5181 and +2.79 pp vs B0 0.4971), followed by E14 (0.5162) and "
            "G4 cDDPM (0.5026), which avoids localized GAN collapse on Class 1."
        ),
        "classes": {
            0: {"name": "Collecting Duct / Connecting Tubule", "desc": "Distal nephron tubular epithelial cells (largest majority class)."},
            1: {"name": "Distal Convoluted Tubule", "desc": "Convoluted tubular epithelial phenotype; visually overlaps majority classes. Hardest minority class."},
            2: {"name": "Glomerular Endothelial Cells", "desc": "Fenestrated endothelial cells lining glomerular capillaries. Minority class."},
            3: {"name": "Interstitial Endothelial Cells", "desc": "Peritubular capillary endothelial cells within the renal interstitium."},
            4: {"name": "Leukocytes", "desc": "Infiltrating immune cells within renal cortex tissue. Minority class."},
            5: {"name": "Podocytes", "desc": "Visceral epithelial cells wrapping glomerular capillaries. Minority class."},
            6: {"name": "Proximal Tubule Segments", "desc": "Abundant proximal convoluted/straight tubular epithelial cells."},
            7: {"name": "Thick Ascending Limb", "desc": "Loop of Henle thick ascending limb epithelial cells."},
        },
    },
}

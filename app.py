"""
ClearDoc
Robust Image Enhancement and Restoration System

Interactive application developed using Streamlit.

The application integrates classical digital image
processing algorithms implemented in the src package.
"""

from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.pipeline import (
    get_available_operations,
    get_available_presets,
    get_preset,
    run_pipeline
)

from src.frequency import (
    compute_fft,
    magnitude_spectrum
)


# ============================================================
# 1. Page Configuration
# ============================================================

st.set_page_config(
    page_title="ClearDoc",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. Project Configuration
# ============================================================

ROOT = Path(__file__).resolve().parent

DEMO = (
    ROOT
    / "dataset"
    / "development"
    / "clean"
    / "001_001.jpg"
)

SUPPORTED_FORMATS = [
    "jpg",
    "jpeg",
    "png",
    "bmp",
    "webp"
]

MAX_PIXELS = 6_000_000


# ============================================================
# 3. Application Styling
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    .main-header {
        background: linear-gradient(
            120deg,
            #0F172A,
            #164E63,
            #0F766E
        );

        padding: 30px 35px;
        border-radius: 18px;
        margin-bottom: 24px;
    }

    .main-title {
        font-size: 38px;
        font-weight: 750;
        color: white;
        margin-bottom: 5px;
    }

    .main-subtitle {
        font-size: 17px;
        color: #D1FAE5;
        margin-bottom: 15px;
    }

    .main-description {
        font-size: 14px;
        color: #CBD5E1;
    }

    .section-title {
        font-size: 23px;
        font-weight: 700;
        margin-top: 12px;
        margin-bottom: 15px;
    }

    .welcome-card {
        border: 1px solid rgba(128,128,128,0.25);
        padding: 25px;
        border-radius: 15px;
        min-height: 175px;
        margin-bottom: 15px;
    }

    .welcome-icon {
        font-size: 30px;
        margin-bottom: 12px;
    }

    .welcome-title {
        font-size: 19px;
        font-weight: 700;
        margin-bottom: 10px;
    }

    .welcome-text {
        font-size: 14px;
        opacity: 0.85;
        line-height: 1.7;
    }

    .footer {
        text-align: center;
        font-size: 13px;
        opacity: 0.7;
        padding: 20px;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 14px;
        padding: 16px;
    }

    div.stButton > button {
        border-radius: 10px;
        min-height: 44px;
        font-weight: 600;
    }

    div.stDownloadButton > button {
        border-radius: 10px;
        min-height: 44px;
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 4. Preset Descriptions
# ============================================================

PRESET_DESCRIPTIONS = {

    "low_light": (
        "Enhance dark images using contrast stretching."
    ),

    "low_contrast": (
        "Expand the intensity range to improve contrast."
    ),

    "histogram_enhancement": (
        "Redistribute intensity values using "
        "histogram equalization."
    ),

    "gaussian_noise": (
        "Reduce Gaussian noise using a spatial "
        "Gaussian filter."
    ),

    "salt_pepper": (
        "Remove impulse noise using a median filter."
    ),

    "blur": (
        "Enhance image details using "
        "Laplacian sharpening."
    ),

    "frequency_denoising": (
        "Suppress high-frequency components using "
        "Gaussian low-pass filtering."
    ),

    "frequency_sharpening": (
        "Enhance details using frequency domain "
        "high-pass filtering."
    ),

    "document_enhancement": (
        "Combine median filtering, contrast stretching "
        "and Laplacian sharpening."
    ),

    "noisy_low_light": (
        "Apply gamma correction followed by "
        "Gaussian filtering."
    ),

    "hybrid": (
        "Combine spatial median filtering with "
        "frequency domain sharpening."
    ),

    "uneven_illumination": (
        "Improve visibility in dark regions using "
        "gamma correction."
    ),

    "noisy_blur": (
        "Reduce Gaussian noise in blurred images."
    ),

    "noisy_low_contrast": (
        "Combine noise removal, contrast enhancement "
        "and sharpening."
    ),

    "gaussian_blur": (
        "Improve blurred image details using "
        "spatial Laplacian sharpening."
    )
}


# ============================================================
# 5. Operation Descriptions
# ============================================================

OPERATION_DESCRIPTIONS = {

    "gamma": (
        "Adjust brightness using a power-law transformation."
    ),

    "stretch": (
        "Expand or compress the image intensity range."
    ),

    "log": (
        "Enhance low-intensity values using a "
        "logarithmic transformation."
    ),

    "negative": (
        "Invert image intensities."
    ),

    "equalize": (
        "Improve global contrast using histogram equalization."
    ),

    "mean": (
        "Smooth the image using neighborhood averaging."
    ),

    "median": (
        "Replace each pixel with its neighborhood median."
    ),

    "gaussian": (
        "Smooth the image using a Gaussian kernel."
    ),

    "laplacian": (
        "Enhance high-frequency details using "
        "second-order derivatives."
    ),

    "frequency_low": (
        "Perform smoothing using frequency domain filtering."
    ),

    "frequency_sharpen": (
        "Enhance image details using high-frequency components."
    )
}


# ============================================================
# 6. Name Formatting
# ============================================================

def label(
    name
):
    """
    Convert internal operation names to readable labels.
    """

    return name.replace(
        "_",
        " "
    ).title()


# ============================================================
# 7. Image Decoding
# ============================================================

def decode_image(
    data
):
    """
    Decode uploaded image bytes into a BGR image.
    """

    if not data:

        raise ValueError(
            "The selected file is empty."
        )

    image_array = np.frombuffer(
        data,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise ValueError(
            "Unable to decode the uploaded image."
        )

    height, width = image.shape[:2]

    if min(height, width) < 7:

        raise ValueError(
            "Image dimensions must be at least 7 x 7."
        )

    if height * width > MAX_PIXELS:

        raise ValueError(
            "Image is too large. "
            "Please use an image up to 6 megapixels."
        )

    return image


# ============================================================
# 8. Manual Processing Controls
# ============================================================

def create_operation_controls(
    operation_name,
    index
):
    """
    Create interactive controls for a selected operation.
    """

    parameters = {}

    def create_slider(
        title,
        minimum,
        maximum,
        default,
        increment
    ):

        return st.slider(

            title,

            min_value=minimum,

            max_value=maximum,

            value=default,

            step=increment,

            key=(
                f"{index}_"
                f"{operation_name}_"
                f"{title}"
            )
        )

    # --------------------------------------------------------
    # Gamma Correction
    # --------------------------------------------------------

    if operation_name == "gamma":

        parameters["gamma"] = create_slider(

            "Gamma",

            0.1,

            3.0,

            0.5,

            0.05
        )

        st.caption(
            "Gamma < 1 brightens the image. "
            "Gamma > 1 darkens it."
        )

    # --------------------------------------------------------
    # Contrast Stretching
    # --------------------------------------------------------

    if operation_name == "stretch":

        lower, upper = create_slider(

            "Output intensity range",

            0,

            255,

            (0, 255),

            1
        )

        parameters["output_min"] = lower

        parameters["output_max"] = upper

    # --------------------------------------------------------
    # Spatial Smoothing Filters
    # --------------------------------------------------------

    if operation_name in (

        "mean",

        "median",

        "gaussian"
    ):

        parameters["kernel_size"] = create_slider(

            "Kernel size",

            3,

            9,

            3,

            2
        )

        st.caption(
            "Larger kernels generally produce "
            "stronger smoothing."
        )

    # --------------------------------------------------------
    # Gaussian Filter
    # --------------------------------------------------------

    if operation_name == "gaussian":

        parameters["sigma"] = create_slider(

            "Sigma",

            0.2,

            4.0,

            1.0,

            0.1
        )

    # --------------------------------------------------------
    # Sharpening Strength
    # --------------------------------------------------------

    if operation_name in (

        "laplacian",

        "frequency_sharpen"
    ):

        parameters["alpha"] = create_slider(

            "Sharpening strength",

            0.0,

            2.0,

            0.5,

            0.05
        )

    # --------------------------------------------------------
    # Laplacian Connectivity
    # --------------------------------------------------------

    if operation_name == "laplacian":

        parameters["connectivity"] = st.radio(

            "Connectivity",

            options=[4, 8],

            horizontal=True,

            key=f"connectivity_{index}"
        )

    # --------------------------------------------------------
    # Frequency Domain Filtering
    # --------------------------------------------------------

    if operation_name.startswith("frequency_"):

        filter_family = st.selectbox(

            "Filter type",

            options=[

                "gaussian",

                "butterworth",

                "ideal"
            ],

            format_func=label,

            key=f"filter_{index}"
        )

        if operation_name == "frequency_low":

            suffix = "low"

        else:

            suffix = "high"

        parameters["filter_type"] = (
            f"{filter_family}_{suffix}"
        )

        parameters["cutoff"] = create_slider(

            "Cutoff frequency (bins)",

            1,

            300,

            50,

            1
        )

        # Butterworth order
        if filter_family == "butterworth":

            parameters["order"] = create_slider(

                "Filter order",

                1,

                8,

                2,

                1
            )

    # --------------------------------------------------------
    # Operations Without Parameters
    # --------------------------------------------------------

    if operation_name in (

        "negative",

        "equalize",

        "log"
    ):

        st.caption(
            "This operation uses default parameters."
        )

    return {

        "name": operation_name,

        "params": parameters
    }


# ============================================================
# 9. Manual Pipeline Builder
# ============================================================

def build_manual_pipeline():
    """
    Allow the user to configure multiple
    processing stages.
    """

    number_of_steps = st.slider(

        "Number of processing steps",

        min_value=1,

        max_value=5,

        value=1,

        step=1
    )

    steps = []

    for index in range(number_of_steps):

        with st.expander(

            f"Step {index + 1}",

            expanded=True
        ):

            operation_name = st.selectbox(

                "Operation",

                options=get_available_operations(),

                format_func=label,

                key=f"operation_{index}"
            )

            st.caption(

                OPERATION_DESCRIPTIONS.get(

                    operation_name,

                    ""
                )
            )

            configuration = create_operation_controls(

                operation_name,

                index
            )

            steps.append(
                configuration
            )

    return steps


# ============================================================
# 10. Application Header
# ============================================================

def display_header():

    st.html("""
    <div class="main-header">
        <div class="main-title">
            ClearDoc
        </div>
        <div class="main-subtitle">
            Robust Image Enhancement and Restoration System
        </div>
        <div class="main-description">
            Classical Digital Image Processing |
            Spatial Filtering |
            Frequency Analysis |
            Quality Assessment
        </div>
    </div>
    """)


# ============================================================
# 11. Welcome Screen
# ============================================================

def display_welcome():

    st.subheader(
        "Enhance your document images"
    )

    st.write(
        "Upload an image from the sidebar or use "
        "a development example to begin."
    )

    column1, column2, column3 = st.columns(3)

    with column1:

        st.html("""
        <div class="welcome-card">
            <div class="welcome-icon">☀️</div>
            <div class="welcome-title">
                Image Enhancement
            </div>
            <div class="welcome-text">
                Improve brightness, contrast and
                document visibility.
            </div>
        </div>
        """)

    with column2:

        st.html("""
        <div class="welcome-card">
            <div class="welcome-icon">🔍</div>
            <div class="welcome-title">
                Image Restoration
            </div>
            <div class="welcome-text">
                Reduce image noise and enhance
                blurred details using classical filters.
            </div>
        </div>
        """)

    with column3:

        st.html("""
        <div class="welcome-card">
            <div class="welcome-icon">📊</div>
            <div class="welcome-title">
                Quality Assessment
            </div>
            <div class="welcome-text">
                Evaluate image quality using
                MSE, PSNR, SSIM and edge preservation.
            </div>
        </div>
        """)

    st.divider()

    st.subheader(
        "System capabilities"
    )

    column1, column2, column3 = st.columns(3)

    column1.metric(
        "Processing Operations",
        len(get_available_operations())
    )

    column2.metric(
        "Available Presets",
        len(get_available_presets())
    )

    column3.metric(
        "Maximum Manual Steps",
        5
    )

    with st.expander("How to use ClearDoc"):

        st.markdown(
            """
            1. Upload a document image.
            2. Optionally upload a clean reference image.
            3. Select Preset or Manual processing.
            4. Adjust the processing parameters.
            5. Click Process Image.
            6. Inspect the results and quality metrics.
            7. Download the enhanced image.
            """
        )

    with st.expander("Supported processing methods"):

        for operation in get_available_operations():

            st.markdown(
                f"**{label(operation)}**"
            )

            st.write(
                OPERATION_DESCRIPTIONS.get(
                    operation,
                    ""
                )
            )


# ============================================================
# 12. Input Image Preview
# ============================================================

def display_input_preview(
    image,
    reference=None
):

    st.subheader(
        "Input Preview"
    )

    height, width = image.shape[:2]

    column1, column2, column3 = st.columns(3)

    column1.metric(
        "Width",
        f"{width} px"
    )

    column2.metric(
        "Height",
        f"{height} px"
    )

    column3.metric(
        "Total Pixels",
        f"{height * width:,}"
    )

    if reference is not None:

        left, right = st.columns(2)

        with left:

            st.image(

                image,

                channels="BGR",

                caption="Input Image",

                use_container_width=True
            )

        with right:

            st.image(

                reference,

                channels="BGR",

                caption="Reference Image",

                use_container_width=True
            )

    else:

        st.image(

            image,

            channels="BGR",

            caption="Input Image",

            width=650
        )

    st.info(
        "Configure the processing settings in the sidebar "
        "and click Process Image."
    )


# ============================================================
# 13. Image Comparison
# ============================================================

def display_comparison(
    result
):

    original = result["original"]

    enhanced = result["enhanced"]

    st.subheader(
        "Before & After"
    )

    left, right = st.columns(2)

    with left:

        st.image(

            original,

            caption="Before Processing",

            use_container_width=True
        )

    with right:

        st.image(

            enhanced,

            caption="After Processing",

            use_container_width=True
        )

    st.caption(
        "Both images are displayed in grayscale "
        "for consistent visual comparison."
    )


# ============================================================
# 14. Execution Statistics
# ============================================================

def display_execution_statistics(
    result
):

    column1, column2, column3, column4 = st.columns(4)

    column1.metric(

        "Executed Steps",

        result["executed_steps"]
    )

    column2.metric(

        "Processing Time",

        f"{result['processing_time_ms']:.2f} ms"
    )

    column3.metric(

        "Total Pipeline Time",

        f"{result['total_time_ms']:.2f} ms"
    )

    column4.metric(

        "Reference",

        "Available"
        if result["has_reference"]
        else "Not Provided"
    )


# ============================================================
# 15. Create Quality Metrics Table
# ============================================================

def create_metrics_table(
    result
):

    metric_names = [

        "brightness",

        "rms_contrast",

        "entropy"
    ]

    if result["has_reference"]:

        metric_names.extend([

            "MSE",

            "RMSE",

            "MAE",

            "PSNR_dB",

            "SSIM",

            "edge_preservation"
        ])

    table = pd.DataFrame({

        "Metric": metric_names,

        "Before": [

            result["before"][name]

            for name in metric_names
        ],

        "After": [

            result["after"][name]

            for name in metric_names
        ]
    })

    return table


# ============================================================
# 16. Quality Metrics Display
# ============================================================

def display_quality_metrics(
    result,
    table
):

    st.subheader(
        "Image Quality Assessment"
    )

    if result["has_reference"]:

        before = result["before"]

        after = result["after"]

        improvement = result[
            "improvement"
        ]

        column1, column2, column3 = st.columns(3)

        column1.metric(

            "MSE",

            f"{after['MSE']:.4f}",

            delta=(
                f"{after['MSE'] - before['MSE']:.4f}"
            ),

            delta_color="inverse"
        )

        column2.metric(

            "PSNR",

            f"{after['PSNR_dB']:.4f} dB",

            delta=(
                f"{improvement['PSNR_gain_dB']:.4f} dB"
            )
        )

        column3.metric(

            "SSIM",

            f"{after['SSIM']:.4f}",

            delta=(
                f"{improvement['SSIM_gain']:.4f}"
            )
        )

        mse_reduction = improvement[
            "MSE_reduction_percent"
        ]

        if mse_reduction is not None:

            if mse_reduction > 0:

                st.success(

                    f"Mean squared error decreased by "
                    f"{mse_reduction:.2f}%."
                )

            elif mse_reduction < 0:

                st.warning(

                    f"Mean squared error increased by "
                    f"{abs(mse_reduction):.2f}%."
                )

            else:

                st.info(
                    "Mean squared error remained unchanged."
                )

        if improvement["SSIM_gain"] < 0:

            st.warning(
                "Structural similarity decreased. "
                "Consider adjusting the processing parameters."
            )

    else:

        st.info(

            "A clean reference image is required to "
            "calculate MSE, PSNR, SSIM and edge preservation. "
            "Image statistics are still available."
        )

    st.dataframe(

        table.round(5),

        hide_index=True,

        use_container_width=True
    )

    with st.expander("Understanding the metrics"):

        st.markdown(
            """
            **MSE — Mean Squared Error**

            Lower values indicate smaller pixel errors.

            **PSNR — Peak Signal-to-Noise Ratio**

            Higher values indicate smaller reconstruction
            errors relative to the reference image.

            **SSIM — Structural Similarity Index**

            Values closer to 1 indicate greater
            structural similarity.

            **Edge Preservation**

            Measures the similarity of gradient magnitudes
            at reference edges.

            **Entropy**

            Describes intensity distribution uncertainty.
            Higher entropy can also result from noise.

            **RMS Contrast**

            Measures the standard deviation of intensities.

            **Brightness**

            Measures the average grayscale intensity.
            """
        )


# ============================================================
# 17. Histogram Visualization
# ============================================================

def display_histogram(
    result
):

    original = result["original"]

    enhanced = result["enhanced"]

    original_histogram = np.bincount(

        original.ravel(),

        minlength=256
    )

    enhanced_histogram = np.bincount(

        enhanced.ravel(),

        minlength=256
    )

    histogram_data = pd.DataFrame({

        "Before": original_histogram,

        "After": enhanced_histogram
    })

    histogram_data.index.name = "Intensity"

    st.subheader(
        "Intensity Histogram"
    )

    st.caption(
        "Horizontal axis: intensity values from 0 to 255. "
        "Vertical axis: number of pixels."
    )

    st.line_chart(

        histogram_data,

        height=350
    )

    left, right = st.columns(2)

    with left:

        st.markdown(
            "**Before Processing**"
        )

        st.bar_chart(

            pd.DataFrame({

                "Pixels": original_histogram
            }),

            height=250
        )

    with right:

        st.markdown(
            "**After Processing**"
        )

        st.bar_chart(

            pd.DataFrame({

                "Pixels": enhanced_histogram
            }),

            height=250
        )

    st.download_button(

        "Download Histogram Data",

        data=histogram_data.to_csv(
            index=True
        ),

        file_name="histogram.csv",

        mime="text/csv"
    )


# ============================================================
# 18. Frequency Spectrum Visualization
# ============================================================

def display_frequency_spectrum(
    result
):

    st.subheader(
        "Fourier Magnitude Spectrum"
    )

    original = result["original"]

    enhanced = result["enhanced"]

    columns = st.columns(2)

    images = [
        original,
        enhanced
    ]

    titles = [

        "Original Spectrum",

        "Enhanced Spectrum"
    ]

    for column, image, title in zip(

        columns,

        images,

        titles
    ):

        centered_fft = compute_fft(
            image
        )

        magnitude = magnitude_spectrum(

            centered_fft,

            logarithmic=True
        )

        normalized = cv2.normalize(

            magnitude,

            None,

            0,

            255,

            cv2.NORM_MINMAX
        )

        spectrum_image = normalized.astype(
            np.uint8
        )

        column.image(

            spectrum_image,

            caption=title,

            use_container_width=True
        )

    st.caption(
        "Logarithmic magnitude spectra are independently "
        "normalized for visualization."
    )

    with st.expander("Understanding the frequency spectrum"):

        st.markdown(
            """
            - The center represents low-frequency components.
            - Outer regions represent higher frequencies.
            - Low frequencies describe gradual intensity changes.
            - High frequencies describe edges, fine details and noise.
            - Frequency filtering modifies selected components.
            """
        )


# ============================================================
# 19. Processing Stages
# ============================================================

def display_processing_stages(
    result
):

    st.subheader(
        "Intermediate Processing Stages"
    )

    if not result["stages"]:

        st.info(
            "No processing operations were executed."
        )

        return

    timing_records = []

    for stage in result["stages"]:

        timing_records.append({

            "Step": stage["step"],

            "Operation": label(
                stage["name"]
            ),

            "Time (ms)": round(
                stage["time_ms"],
                4
            )
        })

    timing_table = pd.DataFrame(
        timing_records
    )

    st.dataframe(

        timing_table,

        hide_index=True,

        use_container_width=True
    )

    for stage in result["stages"]:

        step_number = stage["step"]

        operation_name = label(
            stage["name"]
        )

        with st.expander(

            f"Step {step_number} — {operation_name}",

            expanded=True
        ):

            left, right = st.columns(
                [2, 1]
            )

            with left:

                if stage["image"] is not None:

                    st.image(

                        stage["image"],

                        use_container_width=True
                    )

            with right:

                st.markdown(
                    "**Operation**"
                )

                st.write(
                    operation_name
                )

                st.markdown(
                    "**Execution Time**"
                )

                st.write(
                    f"{stage['time_ms']:.4f} ms"
                )

                st.markdown(
                    "**Parameters**"
                )

                if stage["params"]:

                    st.json(
                        stage["params"]
                    )

                else:

                    st.caption(
                        "Default parameters"
                    )

            # Download intermediate image
            if stage["image"] is not None:

                success, encoded = cv2.imencode(

                    ".png",

                    stage["image"]
                )

                if success:

                    st.download_button(

                        "Download Stage Image",

                        data=encoded.tobytes(),

                        file_name=(
                            f"stage_{step_number}_"
                            f"{stage['name']}.png"
                        ),

                        mime="image/png",

                        key=f"stage_download_{step_number}"
                    )


# ============================================================
# 20. Download Results
# ============================================================

def display_downloads(
    result,
    metrics_table
):

    st.divider()

    st.subheader(
        "Download Results"
    )

    column1, column2, column3 = st.columns(3)

    # --------------------------------------------------------
    # Enhanced image
    # --------------------------------------------------------

    success, encoded_image = cv2.imencode(

        ".png",

        result["enhanced"]
    )

    if success:

        column1.download_button(

            label="Download Enhanced Image",

            data=encoded_image.tobytes(),

            file_name="cleardoc_enhanced.png",

            mime="image/png",

            use_container_width=True
        )

    # --------------------------------------------------------
    # Quality metrics
    # --------------------------------------------------------

    metrics_csv = metrics_table.to_csv(
        index=False
    )

    column2.download_button(

        label="Download Metrics",

        data=metrics_csv,

        file_name="cleardoc_metrics.csv",

        mime="text/csv",

        use_container_width=True
    )

    # --------------------------------------------------------
    # Pipeline configuration
    # --------------------------------------------------------

    configuration_json = json.dumps(

        result["configuration"],

        indent=4
    )

    column3.download_button(

        label="Download Settings",

        data=configuration_json,

        file_name="cleardoc_pipeline.json",

        mime="application/json",

        use_container_width=True
    )


# ============================================================
# 21. Complete Results Dashboard
# ============================================================

def display_results(
    result
):

    st.success(
        "Image processing completed successfully."
    )

    # Image comparison
    display_comparison(
        result
    )

    # Processing statistics
    display_execution_statistics(
        result
    )

    st.divider()

    # Generate metrics table
    metrics_table = create_metrics_table(
        result
    )

    # Interactive results tabs
    quality_tab, histogram_tab, frequency_tab, stages_tab = (
        st.tabs([

            "Quality Metrics",

            "Histogram",

            "Frequency Spectrum",

            "Processing Stages"
        ])
    )

    with quality_tab:

        display_quality_metrics(

            result,

            metrics_table
        )

    with histogram_tab:

        display_histogram(
            result
        )

    with frequency_tab:

        display_frequency_spectrum(
            result
        )

    with stages_tab:

        display_processing_stages(
            result
        )

    # Download section
    display_downloads(

        result,

        metrics_table
    )


# ============================================================
# 22. Sidebar Configuration
# ============================================================

def create_sidebar():

    with st.sidebar:

        st.title(
            "ClearDoc"
        )

        st.caption(
            "Image Processing Controls"
        )

        st.divider()

        # ----------------------------------------------------
        # Image upload
        # ----------------------------------------------------

        st.header(
            "1. Input Image"
        )

        uploaded_file = st.file_uploader(

            "Upload a document image",

            type=SUPPORTED_FORMATS,

            key="input_image"
        )

        use_demo = False

        if uploaded_file is None:

            use_demo = st.checkbox(

                "Use development example",

                value=False
            )

        # ----------------------------------------------------
        # Optional reference
        # ----------------------------------------------------

        reference_file = st.file_uploader(

            "Clean reference image (optional)",

            type=SUPPORTED_FORMATS,

            key="reference_image"
        )

        st.caption(

            "The reference must represent the same "
            "document with matching dimensions "
            "and pixel alignment."
        )

        st.divider()

        # ----------------------------------------------------
        # Processing mode
        # ----------------------------------------------------

        st.header(
            "2. Processing Mode"
        )

        mode = st.radio(

            "Select processing mode",

            options=[

                "Preset",

                "Manual"
            ],

            horizontal=True
        )

        preset_name = None

        # ----------------------------------------------------
        # Preset processing
        # ----------------------------------------------------

        if mode == "Preset":

            preset_name = st.selectbox(

                "Select enhancement preset",

                options=get_available_presets(),

                format_func=label
            )

            st.info(

                PRESET_DESCRIPTIONS.get(

                    preset_name,

                    ""
                )
            )

            steps = get_preset(
                preset_name
            )

        # ----------------------------------------------------
        # Manual processing
        # ----------------------------------------------------

        else:

            steps = build_manual_pipeline()

        st.divider()

        # ----------------------------------------------------
        # Pipeline preview
        # ----------------------------------------------------

        st.header(
            "3. Processing Pipeline"
        )

        for index, configuration in enumerate(
            steps,
            start=1
        ):

            operation = label(
                configuration["name"]
            )

            st.write(
                f"{index}. {operation}"
            )

        with st.expander(
            "View Processing Settings"
        ):

            st.json(steps)

        st.divider()

        # ----------------------------------------------------
        # Processing button
        # ----------------------------------------------------

        process_button = st.button(

            "Process Image",

            type="primary",

            use_container_width=True
        )

        # ----------------------------------------------------
        # Clear results button
        # ----------------------------------------------------

        clear_button = st.button(

            "Clear Results",

            use_container_width=True
        )

        st.divider()

        st.caption(
            "Digital Image Processing"
        )

        st.caption(
            "Classical Algorithms | NumPy"
        )

    return {

        "uploaded_file":
            uploaded_file,

        "reference_file":
            reference_file,

        "use_demo":
            use_demo,

        "mode":
            mode,

        "preset_name":
            preset_name,

        "steps":
            steps,

        "process_button":
            process_button,

        "clear_button":
            clear_button
    }


# ============================================================
# 23. Session State Management
# ============================================================

def clear_results():
    """
    Remove previous processing results.
    """

    st.session_state.pop(
        "result",
        None
    )

    st.session_state.pop(
        "signature",
        None
    )


# ============================================================
# 24. Application Footer
# ============================================================

def display_footer():

    st.divider()

    st.html("""
    <div class="footer">
        ClearDoc | Digital Image Processing Project
        <br>
        Classical Image Enhancement and Restoration
    </div>
    """)
    


# ============================================================
# 25. Main Application
# ============================================================

def main():

    display_header()

    settings = create_sidebar()

    uploaded_file = settings[
        "uploaded_file"
    ]

    reference_file = settings[
        "reference_file"
    ]

    use_demo = settings[
        "use_demo"
    ]

    steps = settings[
        "steps"
    ]

    process_button = settings[
        "process_button"
    ]

    clear_button = settings[
        "clear_button"
    ]

    # --------------------------------------------------------
    # Clear previous results
    # --------------------------------------------------------

    if clear_button:

        clear_results()

    # --------------------------------------------------------
    # Display welcome page
    # --------------------------------------------------------

    if uploaded_file is None and not use_demo:

        clear_results()

        display_welcome()

        display_footer()

        return

    try:

        # ----------------------------------------------------
        # Read image bytes
        # ----------------------------------------------------

        if uploaded_file is not None:

            image_data = uploaded_file.getvalue()

        else:

            if not DEMO.exists():

                raise FileNotFoundError(
                    f"Development image not found: {DEMO}"
                )

            image_data = DEMO.read_bytes()

        # ----------------------------------------------------
        # Read optional reference bytes
        # ----------------------------------------------------

        reference_data = (

            reference_file.getvalue()

            if reference_file is not None

            else None
        )

        # ----------------------------------------------------
        # Detect input and configuration changes
        # ----------------------------------------------------

        signature = (

            image_data,

            reference_data,

            json.dumps(
                steps,
                sort_keys=True
            )
        )

        if (

            st.session_state.get("signature")

            != signature
        ):

            clear_results()

        # ----------------------------------------------------
        # Execute image processing
        # ----------------------------------------------------

        if process_button:

            with st.spinner(
                "Processing image..."
            ):

                image = decode_image(
                    image_data
                )

                reference = (

                    decode_image(reference_data)

                    if reference_data is not None

                    else None
                )

                # Check reference dimensions
                if reference is not None:

                    if reference.shape != image.shape:

                        raise ValueError(

                            "Input and reference images "
                            "must have identical dimensions."
                        )

                # Run integrated processing pipeline
                result = run_pipeline(

                    image=image,

                    steps=steps,

                    reference=reference,

                    keep_stages=True,

                    evaluate_stages=False
                )

                # Store preset information
                if settings["preset_name"] is not None:

                    result["preset_name"] = settings[
                        "preset_name"
                    ]

                # Preserve results between Streamlit reruns
                st.session_state["result"] = result

                st.session_state["signature"] = signature

        # ----------------------------------------------------
        # Display results or preview
        # ----------------------------------------------------

        if "result" in st.session_state:

            display_results(

                st.session_state["result"]
            )

        else:

            image = decode_image(
                image_data
            )

            reference = (

                decode_image(reference_data)

                if reference_data is not None

                else None
            )

            display_input_preview(

                image,

                reference
            )

    # --------------------------------------------------------
    # Error handling
    # --------------------------------------------------------

    except FileNotFoundError as error:

        st.error(
            f"File error: {error}"
        )

    except ValueError as error:

        st.error(
            f"Invalid input: {error}"
        )

    except TypeError as error:

        st.error(
            f"Data type error: {error}"
        )

    except cv2.error as error:

        st.error(
            f"Image decoding error: {error}"
        )

    except MemoryError:

        st.error(

            "Insufficient memory. "
            "Please select a smaller image "
            "or reduce the number of operations."
        )

    except OSError as error:

        st.error(
            f"Image processing error: {error}"
        )

    display_footer()


# ============================================================
# 26. Application Entry Point
# ============================================================

if __name__ == "__main__":

    main()
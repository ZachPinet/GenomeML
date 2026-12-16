This is a file-by-file breakdown of the structure of the GenomeML project.
It aims to document what each file does and how it interacts with other files.

# Inputs

There are two inputs that GenomeML requires. The first is the inputs/columns/ subfolder, which must contain 'column' files. Each file must have n lines and n float values, with each value on its own line, being separated only by the newlines. The names of each column file can be anything, but commonly contain information about the data's lab origin and cell line. 

The second input is seqs.fa, which contains n lines of sequences of 1000 base pairs (A C T and G). Line i in seqs.fa will correspond to line i in each column. 

When the model trains, it is fed a random selection of sequences from the sequence file. For each sequence, it tries to predict the corresponding value. It then receives the corresponding, actual value from whichever column file has been selected and self-adjusts. After training comes testing, where it is fed more sequences from the sequence file that it has never seen before. It predicts those values without seeing the actual values or making further adjustments.

# SRC

## main.py
This file is the entry point for the program. It updates the configs, then determines whether to start the program with or without the GUI.

## config_local.txt
This file is first created and populated by run_window.py and stores local config values that will override the default config values. Any config changes made in the Run Window before the the model is run will be saved here. The file can also be directly edited by the user, and the changes will be applied.

## config.py
This file establishes a dictionary of default config values. It then loads and parses the values from config_local.txt, uses them to replace their respective default values (if valid), and exports them as module-level variables.
These module-level variables are then called by other files after importing config.py.
The code to update the module-level variables is executed as soon as the program starts, and after each time the Run Model button is pressed in the Run Window.

## data_loading.py
This file links together seq-val pairs and shuffles the pair order randomly. It also extracts batch ID values from the names of the column files. Its main function returns arrays of sequences and values, still paired by array position.

## outliers.py
This file logs outliers in the data generated from a workflow. A predicted value is considered an outlier when it falls outside the range given by the fitted LOESS curve +/- (std_dev * STD_MULTIPLIER). When above the upper bound it is considered overfitted, and when below the lower bound it is considered underfitted. Outlier data is saved to the outputs folder.

## training_runner.py
This file loads the input data and passes it through to the relevant workflow. All random seeds are reset here to ensure results can be reproduced.

## utils.py
This file contains helper functions used in various other files, often in multiple workflows. 

### log_bic_score()
This function writes down information to the run_data file.

### one_hot_encode()
This function maps A, C, T, and G to binary for model use.

### one_hot_decode()
This function reverses the mapping to get the original string of DNA base pairs.

### select_model()
This function selects and accesses the file for the config's chosen model and returns the results of its build function to the workflow.

# GUI

## gui_helpers.py
This file contains helpers for the UI windows, including standardized sizing, styling, and mouse wheel scrolling events.

## menu.py
This file generates the window with the UI's main menu.

## Run Window
This file generates the run window, which allows the user to change and save local config values and run a model with them from the UI.

### Run Model Button
When this button is clicked, the chosen configs are saved to the config_local.txt and config.py is reloaded so that its module-level variables can be updated with the new local configs.

# Models
Each file in this folder holds a different model architecture that can easily be selected and swapped into the workflow.

## model1_basic.py
This is the basic model architecture and the default one to be used in case of a selection issue. It has no batch correction features.

## model2_keras_BC.py
This model adds a BatchCorrectionLayer, built on Keras, to the architecture. It is Feature-wise Linear Modulation (FiLM) style with batch-specific affine normalization.

## model3_batch_embed_concat.py
This model adds a batch embedding that is concatenated with the latent feature vector before the dense layers (batch-embedding concatenation).

## model4_conditional_bn.py
This model uses Conditional Batch Normalization (CBN) in the convolutional stack, modulating channels with batch-specific scale and shift parameters.

## model5_conditional_film.py
This model uses Conditional FiLM: a batch embedding goes through an MLP to generate gamma/beta that modulate the latent feature vector.

contrasting learning gets only the shared features from two compared

# Workflows

## double_columns.py
This is the main logic for the Double Columns mode. The model is trained on one column file and tested on the other.

## ensemble.py
This is the main logic for Ensemble mode. Predictions are averaged from multiple models.

## pca.py
This is the main logic for PCA mode. The entire dataset is used to create PCA components, which are looped over.

## single_columns.py
This is the main logic for the Single Columns mode, the 'default'. The model is trained on parts of one column file and tested on the rest of the values from the same file.

# Graphs

## dot_plot.py
The dot plot function is called in every workflow to visualize the model's predictions against the real values.

# Outputs

## components
Each PCA component is saved here during a run in PCA mode.

## ensemble
Ensemble mode saves its outputs here.

## graphs
This folder contains any and all graphs generated by the program. Each run of the model generates a dot plot by default, but other graphs may be created and stored here.

## outliers_complex
This folder holds files that store aggregated outlier data across multiple runs, and are edited or appended to when the outlier mode is 'complex' or 'both'. Each line in a file has a complete sequence, the total number of times the sequence has been marked as an outlier, the name of each values column or scenario it was found as an outlier in, and whether it was overfitted or underfitted in the column. The names of the files inside are determined by a config variable so that outlier data can be seprated into multiple files by using different file names.

## outliers_percent
This folder holds files that store aggregated outlier data from multiple runs. Each run adds its own line to a file, and each line has the name of the values column or scenario, the number of outliers detected, and the percent of the total predicted values that were outliers. The names of the files inside are determined by a config variable so that outlier data can be separated into multiple files by using different file names.

## outliers_simple
This folder holds outlier files generated by a run when the outlier mode is 'simple' or 'both'. Each file is named after the run's values column or scenario, and each line has a complete outlier sequence and whether it was overfitted or underfitted. 

## run_data
This folder holds files that store aggregated data about each run from multiple runs. Each run adds its own line to a file, and each line has the name of the values column or scenario, the BIC score, the Pearson correlation coefficient, the SMSE value, the model's number of parameters, and any other run details. Currently, the only details are the two column file numbers used in Double COlumns.
import os
import sys
sys.path.insert(0, os.path.abspath('..'))

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'kurDISTANCE'
copyright = '2026, Mateusz Zacharecki'
author = 'Mateusz Zacharecki'
release = '1.0.0'

html_title = ""

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'myst_parser',
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'furo'

html_theme_options = {
    "light_logo": "logo.png",
    "dark_logo": "logo.png",

    "light_css_variables": {
        "color-brand-primary": "#2c9f45",
        "color-brand-content": "#4e342e",
        "color-sidebar-background": "#f4e9d9",
        "color-sidebar-item-background--hover": "#e8dcc8",
        "color-sidebar-brand-text": "#4e342e",
        "color-sidebar-caption-text": "#4e342e",
        "color-admonition-title--note": "#e4002b",
        "color-admonition-title-background--note": "#f4e9d9",
    },
    
    "dark_css_variables": {
        "color-brand-primary": "#2c9f45",
        "color-brand-content": "#c19a6b",
        "color-sidebar-background": "#1e1a19", 
        "color-background-primary": "#121110",
        "color-sidebar-link-text": "#c19a6b",
        "color-sidebar-caption-text": "#c19a6b",
        "color-sidebar-brand-text": "#c19a6b",
    },
}

html_static_path = ['_static']
html_css_files = ['custom.css']

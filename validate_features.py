
from feature_extraction_30 import (
    extract_features_30,
    FEATURE_NAMES
)

# Test website
url = "https://www.google.com"

features = extract_features_30(url)

# Allowed values from the original dataset
allowed_values = {
    "having_IP_Address": [-1, 1],
    "URL_Length": [-1, 0, 1],
    "Shortining_Service": [-1, 1],
    "having_At_Symbol": [-1, 1],
    "double_slash_redirecting": [-1, 1],
    "Prefix_Suffix": [-1, 1],
    "having_Sub_Domain": [-1, 0, 1],
    "SSLfinal_State": [-1, 0, 1],
    "Domain_registeration_length": [-1, 1],
    "Favicon": [-1, 1],
    "port": [-1, 1],
    "HTTPS_token": [-1, 1],
    "Request_URL": [-1, 1],
    "URL_of_Anchor": [-1, 0, 1],
    "Links_in_tags": [-1, 0, 1],
    "SFH": [-1, 0, 1],
    "Submitting_to_email": [-1, 1],
    "Abnormal_URL": [-1, 1],
    "Redirect": [0, 1],
    "on_mouseover": [-1, 1],
    "RightClick": [-1, 1],
    "popUpWidnow": [-1, 1],
    "Iframe": [-1, 1],
    "age_of_domain": [-1, 1],
    "DNSRecord": [-1, 1],
    "web_traffic": [-1, 0, 1],
    "Page_Rank": [-1, 1],
    "Google_Index": [-1, 1],
    "Links_pointing_to_page": [-1, 0, 1],
    "Statistical_report": [-1, 1]
}

print("===================================")
print("       FEATURE VALIDATION")
print("===================================")

for name in FEATURE_NAMES:
    value = features[name]

    if value is None:
        status = "UNAVAILABLE"
    elif value in allowed_values[name]:
        status = "VALID VALUE"
    else:
        status = "INVALID VALUE"

    print(f"{name}: {value} - {status}")

print("\nValidation completed!")

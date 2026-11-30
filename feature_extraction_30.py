
# ==========================================
# 30-FEATURE PHISHING WEBSITE EXTRACTION
# ==========================================

import re
import ipaddress
import socket
import requests
import whois
import dns.resolver
import tldextract

from urllib.parse import urlparse, urljoin
from bs4 import BeautifulSoup
from datetime import datetime, timezone


SHORTENING_SERVICES = [
    "bit.ly", "tinyurl.com", "t.co", "goo.gl",
    "ow.ly", "is.gd", "buff.ly", "adf.ly",
    "bit.do", "cutt.ly", "shorturl.at",
    "tiny.cc", "rebrand.ly"
]

FEATURE_NAMES = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "Domain_registeration_length",
    "Favicon",
    "port",
    "HTTPS_token",
    "Request_URL",
    "URL_of_Anchor",
    "Links_in_tags",
    "SFH",
    "Submitting_to_email",
    "Abnormal_URL",
    "Redirect",
    "on_mouseover",
    "RightClick",
    "popUpWidnow",
    "Iframe",
    "age_of_domain",
    "DNSRecord",
    "web_traffic",
    "Page_Rank",
    "Google_Index",
    "Links_pointing_to_page",
    "Statistical_report"
]


def extract_features_30(user_url):

    # Normalize URL
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", user_url):
        user_url = "http://" + user_url

    parsed = urlparse(user_url)
    hostname = parsed.hostname

    if not hostname:
        raise ValueError("Invalid website URL.")

    hostname = hostname.lower()

    # Initialize all features as unavailable.
    # None means the feature has NOT been measured.
    features = {name: None for name in FEATURE_NAMES}

    # ======================================
    # 1. having_IP_Address
    # ======================================

    try:
        ipaddress.ip_address(hostname)
        features["having_IP_Address"] = -1
    except ValueError:
        features["having_IP_Address"] = 1

    # ======================================
    # 2. URL_Length
    # ======================================

    length = len(user_url)

    if length < 54:
        features["URL_Length"] = -1
    elif length <= 75:
        features["URL_Length"] = 0
    else:
        features["URL_Length"] = 1

    # ======================================
    # 3. Shortining_Service
    # ======================================

    features["Shortining_Service"] = (
        -1 if hostname in SHORTENING_SERVICES else 1
    )

    # ======================================
    # 4. having_At_Symbol
    # ======================================

    features["having_At_Symbol"] = (
        -1 if "@" in user_url else 1
    )

    # ======================================
    # 5. double_slash_redirecting
    # ======================================

    protocol_position = user_url.find("://") + 3
    path_position = user_url.find("//", protocol_position)

    features["double_slash_redirecting"] = (
        -1 if path_position != -1 else 1
    )

    # ======================================
    # 6. Prefix_Suffix
    # ======================================

    features["Prefix_Suffix"] = (
        -1 if "-" in hostname else 1
    )

    # ======================================
    # 7. having_Sub_Domain
    # ======================================

    extracted = tldextract.extract(hostname)
    subdomain = extracted.subdomain

    if not subdomain or subdomain == "www":
        features["having_Sub_Domain"] = 1
    elif subdomain.count(".") == 0:
        features["having_Sub_Domain"] = 0
    else:
        features["having_Sub_Domain"] = -1

    # ======================================
    # 8. SSLfinal_State
    # ======================================

    if parsed.scheme == "https":
        try:
            response = requests.get(
                user_url,
                timeout=8,
                allow_redirects=True
            )

            if response.url.startswith("https://"):
                features["SSLfinal_State"] = 1
            else:
                features["SSLfinal_State"] = -1

        except requests.exceptions.SSLError:
            features["SSLfinal_State"] = -1

        except requests.RequestException:
            features["SSLfinal_State"] = None
    else:
        features["SSLfinal_State"] = -1

    # ======================================
    # 9. Domain_registeration_length
    # ======================================

    try:
        domain_info = whois.whois(hostname)
        expiration = domain_info.expiration_date
        creation = domain_info.creation_date

        if isinstance(expiration, list):
            expiration = expiration[0]

        if isinstance(creation, list):
            creation = creation[0]

        if expiration and creation:
            registration_days = (
                expiration - creation
            ).days

            features["Domain_registeration_length"] = (
                1 if registration_days >= 365 else -1
            )

    except Exception:
        pass

    # ======================================
    # 10. Favicon
    # ======================================

    # ======================================
    # 11. port
    # ======================================

    port = parsed.port

    if port is None or port in (80, 443):
        features["port"] = 1
    else:
        features["port"] = -1

    # ======================================
    # 12. HTTPS_token
    # ======================================

    features["HTTPS_token"] = (
        -1 if "https" in hostname else 1
    )

    # ======================================
    # WEBSITE HTML EXTRACTION
    # ======================================

    response = None
    soup = None

    try:
        response = requests.get(
            user_url,
            timeout=10,
            allow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        final_url = response.url
        final_host = urlparse(final_url).hostname or hostname

        # ==================================
        # 10. Favicon
        # ==================================

        icon = soup.find(
            "link",
            rel=lambda value: value and "icon" in str(value).lower()
        )

        if icon and icon.get("href"):
            icon_url = urljoin(final_url, icon["href"])
            icon_host = urlparse(icon_url).hostname

            features["Favicon"] = (
                1 if icon_host == final_host else -1
            )
        else:
            features["Favicon"] = -1

        # ==================================
        # 13. Request_URL
        # ==================================

        resources = soup.find_all(["img", "audio", "video", "source"])
        external_resources = 0

        for item in resources:
            src = item.get("src")

            if src:
                resource_host = urlparse(
                    urljoin(final_url, src)
                ).hostname

                if resource_host and resource_host != final_host:
                    external_resources += 1

        if resources:
            ratio = external_resources / len(resources)
            features["Request_URL"] = (
                -1 if ratio >= 0.5 else 1
            )

        # ==================================
        # 14. URL_of_Anchor
        # ==================================

        anchors = soup.find_all("a", href=True)

        if anchors:
            suspicious = 0

            for anchor in anchors:
                href = anchor["href"].strip()

                target_host = urlparse(
                    urljoin(final_url, href)
                ).hostname

                if (
                    not href
                    or href.startswith("#")
                    or "javascript:" in href.lower()
                    or (
                        target_host
                        and target_host != final_host
                    )
                ):
                    suspicious += 1

            ratio = suspicious / len(anchors)
            features["URL_of_Anchor"] = (
                -1 if ratio >= 0.5 else 1
            )

        # ==================================
        # 15. Links_in_tags
        # ==================================

        tag_links = soup.find_all(
            ["meta", "script", "link"]
        )

        external_tag_links = 0
        total_tag_links = 0

        for tag in tag_links:
            value = tag.get("href") or tag.get("src")

            if value:
                total_tag_links += 1

                target_host = urlparse(
                    urljoin(final_url, value)
                ).hostname

                if target_host and target_host != final_host:
                    external_tag_links += 1

        if total_tag_links:
            ratio = external_tag_links / total_tag_links
            features["Links_in_tags"] = (
                -1 if ratio >= 0.5 else 1
            )

        # ==================================
        # 16. SFH
        # ==================================

        forms = soup.find_all("form")

        if forms:
            suspicious_forms = 0

            for form in forms:
                action = form.get("action", "").strip()

                action_host = urlparse(
                    urljoin(final_url, action)
                ).hostname

                if (
                    not action
                    or action.lower() == "about:blank"
                    or (
                        action_host
                        and action_host != final_host
                    )
                ):
                    suspicious_forms += 1

            features["SFH"] = (
                -1 if suspicious_forms else 1
            )

        # ==================================
        # 17. Submitting_to_email
        # ==================================

        page_source = response.text.lower()

        features["Submitting_to_email"] = (
            -1 if "mailto:" in page_source
            or "mail(" in page_source else 1
        )

        # ==================================
        # 18. Abnormal_URL
        # ==================================

        features["Abnormal_URL"] = (
            1 if extracted.domain in hostname else -1
        )

        # ==================================
        # 19. Redirect
        # ==================================

        redirect_count = len(response.history)

        features["Redirect"] = (
            0 if redirect_count <= 1 else 1
        )

        # ==================================
        # 20. on_mouseover
        # ==================================

        features["on_mouseover"] = (
            -1 if "onmouseover" in page_source else 1
        )

        # ==================================
        # 21. RightClick
        # ==================================

        right_click_patterns = [
            "event.button==2",
            "event.button == 2",
            "contextmenu"
        ]

        features["RightClick"] = (
            -1 if any(
                pattern in page_source
                for pattern in right_click_patterns
            ) else 1
        )

        # ==================================
        # 22. popUpWidnow
        # ==================================

        features["popUpWidnow"] = (
            -1 if "window.open(" in page_source else 1
        )

        # ==================================
        # 23. Iframe
        # ==================================

        features["Iframe"] = (
            -1 if soup.find("iframe") else 1
        )

        # ==================================
        # 24. age_of_domain
        # ==================================

        try:
            creation = domain_info.creation_date

            if isinstance(creation, list):
                creation = creation[0]

            if creation:
                if creation.tzinfo is None:
                    creation = creation.replace(
                        tzinfo=timezone.utc
                    )

                age_days = (
                    datetime.now(timezone.utc) - creation
                ).days

                features["age_of_domain"] = (
                    1 if age_days >= 180 else -1
                )

        except Exception:
            pass

    except requests.RequestException:
        pass

    # ======================================
    # 25. DNSRecord
    # ======================================

    try:
        dns.resolver.resolve(hostname, "A")
        features["DNSRecord"] = 1

    except Exception:
        features["DNSRecord"] = -1

    # ======================================
    # 26-30. HISTORICAL / REPUTATION DATA
    # ======================================

    # These cannot be reliably obtained using
    # the installed libraries alone.
    #
    # None means unavailable, NOT legitimate.

    features["web_traffic"] = None
    features["Page_Rank"] = None
    features["Google_Index"] = None
    features["Links_pointing_to_page"] = None
    features["Statistical_report"] = None

    return features


# ==========================================
# TEST EXTRACTION
# ==========================================

if __name__ == "__main__":

    test_url = input("Enter a website URL: ")

    try:
        result = extract_features_30(test_url)

        print("\n===================================")
        print("     30 FEATURE EXTRACTION")
        print("===================================")

        for number, (name, value) in enumerate(
            result.items(), start=1
        ):
            status = (
                "UNAVAILABLE" if value is None else str(value)
            )

            print(f"{number}. {name}: {status}")

        available = sum(
            value is not None for value in result.values()
        )

        print("\nAvailable features:", available, "/ 30")
        print("Unavailable features:", 30 - available)

    except ValueError as error:
        print("\nError:", error)

/*
 * app.js — shared behavior across NBAPredictor pages:
 *   - autocomplete search (GET /search?q=) with a Bootstrap-styled dropdown
 *   - a full-page loading overlay shown while a predict/compare form submits
 */

const AUTOCOMPLETE_MIN_CHARS = 2;
const AUTOCOMPLETE_DEBOUNCE_MS = 200;

function showLoadingOverlay(message) {
    const overlay = document.getElementById("loading-overlay");
    if (!overlay) return;
    const msgEl = overlay.querySelector(".loading-message");
    if (msgEl && message) msgEl.textContent = message;
    overlay.classList.add("show");
}

function hideLoadingOverlay() {
    const overlay = document.getElementById("loading-overlay");
    if (overlay) overlay.classList.remove("show");
}

/**
 * Wire up one autocomplete search input.
 *   inputEl     — the text <input>
 *   dropdownEl  — the <div> the suggestion buttons get rendered into
 *   formEl      — the enclosing <form> (submitted on selection if autoSubmit)
 *   autoSubmit  — if true, clicking/selecting a suggestion submits the form
 *                 immediately (landing + results page search: "clicking a
 *                 name navigates directly to their prediction page").
 *                 If false, selecting just fills the field (compare page,
 *                 where two fields need to be filled before submitting).
 */
function initAutocomplete(inputEl, dropdownEl, formEl, autoSubmit) {
    if (!inputEl || !dropdownEl) return;
    let debounceTimer = null;
    let activeController = null;

    function closeDropdown() {
        dropdownEl.classList.remove("show");
        dropdownEl.innerHTML = "";
    }

    function renderResults(names) {
        dropdownEl.innerHTML = "";
        if (!names.length) {
            closeDropdown();
            return;
        }
        names.forEach((name) => {
            const item = document.createElement("button");
            item.type = "button";
            item.className = "dropdown-item autocomplete-item";
            item.textContent = name;
            item.addEventListener("click", () => {
                inputEl.value = name;
                closeDropdown();
                if (autoSubmit && formEl) {
                    const message = formEl.dataset.loadingMessage || "Analyzing player...";
                    showLoadingOverlay(message);
                    formEl.submit();
                } else {
                    inputEl.dispatchEvent(new Event("autocomplete:select"));
                }
            });
            dropdownEl.appendChild(item);
        });
        dropdownEl.classList.add("show");
    }

    inputEl.addEventListener("input", () => {
        const query = inputEl.value.trim();
        clearTimeout(debounceTimer);
        if (query.length < AUTOCOMPLETE_MIN_CHARS) {
            closeDropdown();
            return;
        }
        debounceTimer = setTimeout(() => {
            if (activeController) activeController.abort();
            activeController = new AbortController();
            fetch(`/search?q=${encodeURIComponent(query)}`, { signal: activeController.signal })
                .then((res) => res.json())
                .then((data) => renderResults(data.results || []))
                .catch((err) => {
                    if (err.name !== "AbortError") closeDropdown();
                });
        }, AUTOCOMPLETE_DEBOUNCE_MS);
    });

    inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Escape") closeDropdown();
    });

    document.addEventListener("click", (e) => {
        if (!inputEl.contains(e.target) && !dropdownEl.contains(e.target)) {
            closeDropdown();
        }
    });
}

document.addEventListener("DOMContentLoaded", () => {
    // Any <input data-autocomplete> auto-wires against the
    // .autocomplete-dropdown inside its nearest .autocomplete-field
    // wrapper and its enclosing <form>. Using .closest() here (rather
    // than inputEl.parentElement) so this still finds the dropdown even
    // when the input is nested inside an extra wrapper like
    // .input-group (landing + results page search bars).
    document.querySelectorAll("[data-autocomplete]").forEach((inputEl) => {
        const fieldEl = inputEl.closest(".autocomplete-field") || inputEl.parentElement;
        const dropdownEl = fieldEl.querySelector(".autocomplete-dropdown");
        const formEl = inputEl.closest("form");
        const autoSubmit = inputEl.dataset.autocomplete !== "no-submit";
        initAutocomplete(inputEl, dropdownEl, formEl, autoSubmit);
    });

    // Any <form data-loading-overlay> shows the loading overlay on submit
    // (e.g. the main search form, example-player chips, comparable-player
    // quick links, and the compare form).
    document.querySelectorAll("form[data-loading-overlay]").forEach((form) => {
        form.addEventListener("submit", () => {
            showLoadingOverlay(form.dataset.loadingMessage);
        });
    });
});

// Guards against the overlay staying visible if the user navigates back
// (bfcache) to a page mid-"loading".
window.addEventListener("pageshow", hideLoadingOverlay);

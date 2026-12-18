-- Tables for inspection history and reviewer verdicts.
-- The model's recommendation (inspections) and the human verdict (reviews) are stored separately,
-- so you can always see what the model said and what the reviewer decided.

CREATE TABLE IF NOT EXISTS inspections (
    inspection_id     CHAR(36)     NOT NULL PRIMARY KEY,          -- UUID4 made by the API
    created_at        DATETIME(3)  NOT NULL,                      -- UTC
    image_name        VARCHAR(255) NULL,                          -- uploaded file name (no image bytes stored)
    detector_name     VARCHAR(32)  NOT NULL,                      -- 'template' or 'patch'
    detector_version  VARCHAR(64)  NOT NULL,                      -- e.g. patch-8a3d6172 (settings + cutoffs fingerprint)
    score             DOUBLE       NOT NULL,                      -- raw anomaly score
    recommendation    ENUM('Pass', 'Review', 'Flag') NOT NULL,
    review_cutoff     DOUBLE       NOT NULL,
    flag_cutoff       DOUBLE       NULL,                          -- NULL if cutoffs collapsed (Pass/Review only)
    latency_ms        DOUBLE       NOT NULL,                      -- API request time: decode + inspect + heatmap
    model_ms          DOUBLE       NOT NULL,                      -- detector model step only
    INDEX idx_created (created_at)
);

CREATE TABLE IF NOT EXISTS reviews (
    review_id      BIGINT       NOT NULL AUTO_INCREMENT PRIMARY KEY,
    inspection_id  CHAR(36)     NOT NULL,
    reviewed_at    DATETIME(3)  NOT NULL,                         -- UTC
    outcome        ENUM('good', 'confirmed_defect', 'unsure') NOT NULL,
    CONSTRAINT fk_reviews_inspection FOREIGN KEY (inspection_id)
        REFERENCES inspections (inspection_id) ON DELETE CASCADE,
    INDEX idx_inspection (inspection_id, review_id)
);

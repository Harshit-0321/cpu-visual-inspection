-- Run once as the MySQL root user, e.g.:
--   mysql -u root -p < sql\setup_database.sql          (cmd.exe)
--   Get-Content sql\setup_database.sql | mysql -u root -p   (PowerShell)
-- Replace CHANGE_ME with your own password and put the same value in .env.

CREATE DATABASE IF NOT EXISTS capsule_inspection CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER IF NOT EXISTS 'inspector'@'localhost' IDENTIFIED BY 'CHANGE_ME';
GRANT SELECT, INSERT, CREATE, INDEX, REFERENCES ON capsule_inspection.* TO 'inspector'@'localhost';
FLUSH PRIVILEGES;

-- Optional: separate database used only by the automated tests (pytest), so test rows never mix with real history.
CREATE DATABASE IF NOT EXISTS capsule_inspection_test CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
GRANT SELECT, INSERT, CREATE, INDEX, REFERENCES ON capsule_inspection_test.* TO 'inspector'@'localhost';
FLUSH PRIVILEGES;

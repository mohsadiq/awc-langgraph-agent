-- Copied from sqlguard-mcp db/init.sql (commit 7580228). Restores AdventureWorksLT
-- and creates the read-only copilot_ro login with column DENYs on customer PII.
IF DB_ID('AdventureWorksLT') IS NULL
BEGIN
    RESTORE DATABASE AdventureWorksLT
    FROM DISK = '/backup/aw.bak'
    WITH MOVE 'AdventureWorksLT2022_Data' TO '/var/opt/mssql/data/AdventureWorksLT.mdf',
         MOVE 'AdventureWorksLT2022_Log'  TO '/var/opt/mssql/data/AdventureWorksLT.ldf',
         REPLACE;
END
GO
USE AdventureWorksLT;
GO
IF SUSER_ID('copilot_ro') IS NULL
    CREATE LOGIN copilot_ro WITH PASSWORD = '$(ReaderPassword)', CHECK_POLICY = ON;
GO
IF USER_ID('copilot_ro') IS NULL CREATE USER copilot_ro FOR LOGIN copilot_ro;
GO
GRANT SELECT ON SCHEMA::SalesLT TO copilot_ro;
DENY SELECT ON SalesLT.Customer (PasswordHash, PasswordSalt, EmailAddress, Phone) TO copilot_ro;
GO
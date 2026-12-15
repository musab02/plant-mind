# OT Security Incident Runbook

## Alert Triage
When `/security/alerts` or `/security/score` reports an `ot_network` anomaly (`warning` or `critical`) affecting PLC-L2-04 or Pump P-204:
1. **Isolate & Verify**: Confirm whether scheduled PLC maintenance is active. Unauthorized Modbus write bursts (`modbus_writes` spike) indicate potential command injection or misconfigured SCADA polling.
2. **Protect Physical Asset**: Cross-check PdM health (`pdm.health`) to verify no unsafe speed/valve setpoint changes occurred.
3. **Audit & Escalate**: Admin must inspect `/security/audit` for hash-chain integrity and recent tool authorizations before clearing the alert.

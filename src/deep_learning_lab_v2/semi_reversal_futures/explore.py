from _db import q
print(q("SELECT DISTINCT PROD_NM, MKT_NM, SRC FROM krx_futures_daily WHERE PROD_NM LIKE '%%삼성전자%%' OR PROD_NM LIKE '%%하이닉스%%' OR ISU_NM LIKE '%%삼성전자%%' LIMIT 30").to_string())
print(q("SELECT MIN(BAS_DD) a, MAX(BAS_DD) b, COUNT(*) n, COUNT(DISTINCT ISU_CD) k FROM krx_futures_daily WHERE ISU_NM LIKE '%%삼성전자%%' AND ISU_NM NOT LIKE '%%SP%%'").to_string())
print(q("SELECT * FROM krx_futures_daily WHERE ISU_NM LIKE '%%삼성전자%%' AND BAS_DD='20240605' LIMIT 12").to_string())
print(q("SELECT * FROM krx_futures_daily WHERE ISU_NM LIKE '%%하이닉스%%' AND BAS_DD='20121205' LIMIT 8").to_string())

@echo off
rem Eight stress levels with the base mesh, and the coarse and fine meshes at the highest level.
cd /d "%~dp0"
if not exist jobs mkdir jobs
cd jobs
for %%S in (140 160 180 200 220 240 260 280) do (
  call abaqus cae noGUI=..\weld_model.py -- %%S base
  call abaqus python ..\extract_weld.py weld_%%S_base
)
for %%M in (coarse fine) do (
  call abaqus cae noGUI=..\weld_model.py -- 280 %%M
  call abaqus python ..\extract_weld.py weld_280_%%M
)
pause

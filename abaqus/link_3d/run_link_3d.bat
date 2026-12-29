@echo off
rem Runs the link models one after the other and extracts the results.
rem First: python make_link_deck.py. CPUS can be changed to suit the licence.
set CPUS=4
cd /d "%~dp0jobs"
for %%R in (D145_elastic D145_elastic_coarse D145_elastic_fine D76_coarse_damped D114 D142_coarse D171 D114_coarse D171_coarse D171_coarse_damped D76_standard D171_standard) do (
  call abaqus job=link_%%R cpus=%CPUS% ask_delete=OFF interactive
  call abaqus python ..\extract_link.py %%R
)
pause

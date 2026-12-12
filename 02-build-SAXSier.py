import PyInstaller.__main__
import sys
import os
import platform

def build():
    app_name = "SAXSier"
    main_script = "SAXSier-v5.py"
    
    os_type = platform.system()
    
    # Separator for add-data depends on OS (Windows uses ';', Mac/Linux use ':')
    sep = ';' if os_type == 'Windows' else ':'
    
    args = [
        main_script,
        f'--name={app_name}',
        '--noconsole',
        '--clean',
        '--windowed',
        '--runtime-hook=runtime_hook.py',
        
        # --- STEP 2 IS HERE ---
        # This tells PyInstaller: "Take the folder 'pkg_mpl_cache' from my computer 
        # and put it inside the app, naming it 'pkg_mpl_cache'."
        f'--add-data=pkg_mpl_cache{sep}pkg_mpl_cache', 
        # ----------------------
        
        # Hidden Imports
        '--hidden-import=matplotlib.backends.backend_qtagg', 
        '--hidden-import=matplotlib.backends.backend_svg',   
        '--hidden-import=matplotlib.backends.backend_pdf',
        '--hidden-import=PySide6.QtXml',
        '--hidden-import=scipy.special.cython_special',
        '--hidden-import=scipy.spatial.transform._rotation_groups',
        '--hidden-import=numba',
        
        # Excludes
        '--exclude-module=tkinter',
        '--exclude-module=ipython',
        '--exclude-module=notebook',
    ]

    if os_type == 'Darwin':
        icon_file = 'sexier.icns'
        if os.path.exists(icon_file):
            args.append(f'--icon={icon_file}')
            args.append(f'--add-data={icon_file}:.')
        args.append('--osx-bundle-identifier=com.saxsier.analysis')
        
    elif os_type == 'Windows':
        args.append('--onefile')
        icon_file = 'sexier.ico'
        if os.path.exists(icon_file):
            args.append(f'--icon={icon_file}')

    print(f"--- Building {app_name} for {os_type} ---")
    PyInstaller.__main__.run(args)
    print(f"--- Build Complete. ---")

if __name__ == '__main__':
    build()
import sys
import time
import os, csv
import logging
from functools import wraps
from pathlib import Path
import numpy as np
import pandas as pd   

from qtpy import QtCore, QtGui, QtWidgets, uic
from qtpy.QtCore import QTimer, QAbstractTableModel, Qt
from qtpy.QtWidgets import (QApplication, QMainWindow, QSizePolicy, QTextEdit, QVBoxLayout, QMessageBox, QFileDialog,)
from qtpy.QtGui import QIntValidator, QDoubleValidator, QRegularExpressionValidator

from matplotlib.backends.backend_qtagg import FigureCanvas
from matplotlib.backends.backend_qtagg import  NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from lmfit import Parameters, minimize, fit_report

from ..tas.taipan import Taipan
from ..tas.sika import Sika
from ..utils.toolfunc import fit_peak, three_peaks_on_slope_residual, strisfloat, strisint

logger = logging.getLogger(__name__)


def _close_loading_progress_on_exit(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        try:
            return method(self)
        finally:
            progress = getattr(self, "_loading_progress", None)
            if progress is not None:
                progress.close()
                self._loading_progress = None

    return wrapped


def parse_number_string(s):
    elements = s.split(",")  # Split by comma to get individual elements
    result = []
    
    for element in elements:
        sub_elements = list(map(int, element.split("+")))  # Split by "+" and convert to integers
        if len(sub_elements) == 1:
            result.append(sub_elements[0])  # If there's only one number, add it as an integer
        else:
            result.append(sub_elements)  # Otherwise, add as a list
    
    return result


class pandasModel(QAbstractTableModel):

    def __init__(self, data):
        QAbstractTableModel.__init__(self)
        self._data = data

    def rowCount(self, parent=None):
        return self._data.shape[0]

    def columnCount(self, parnet=None):
        return self._data.shape[1]

    def data(self, index, role=Qt.DisplayRole):
        if index.isValid():
            if role == Qt.DisplayRole:
                return str(self._data.iloc[index.row(), index.column()])
        return None

    def headerData(self, col, orientation, role):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return self._data.columns[col]
        return None


class TASCanvas(FigureCanvas):
    def __init__(self, parent=None, width=451, height=281, dpi=300):
        self.fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor='w', edgecolor='k')
        self.fig.subplots_adjust(bottom=0.15, left=0.15)

        self.axes = self.fig.add_subplot(111)
        AxPos  = [0.16, 0.16, 0.82, 0.82]
        self.axes.set_position(AxPos)
        self.axes.set_xlabel("E[meV]")
        self.axes.set_ylabel("Count")
        
        
        FigureCanvas.__init__(self, self.fig)
        self.setParent(parent)

        FigureCanvas.setSizePolicy(self, QSizePolicy.Expanding, QSizePolicy.Expanding)
        FigureCanvas.updateGeometry(self)



class BrowseCanvas(TASCanvas):
    def __init__(self, *args, **kwargs):
        super(BrowseCanvas, self).__init__(*args, **kwargs)
        

class GraphCanvas(TASCanvas):
    def __init__(self, *args, **kwargs):
        super(GraphCanvas, self).__init__(*args, **kwargs)
        AxPos  = [0.10, 0.10, 0.82, 0.82]
        self.axes.set_position(AxPos)
        TASCanvas.updateGeometry(self)
        
class ContourCanvas(FigureCanvas):
    def __init__(self, parent=None, width=531, height=531, dpi=100):
        self.fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor='w', edgecolor='k')
        self.fig.subplots_adjust(bottom=0.15, left=0.15)

        self.axes = self.fig.add_subplot(111)
        #AxPos  = [0.16, 0.16, 0.82, 0.82]
        #self.axes.set_position(AxPos)
        #self.axes.set_xlabel("E[meV]")
        #self.axes.set_ylabel("Count")
        
        
        FigureCanvas.__init__(self, self.fig)
        self.setParent(parent)

        FigureCanvas.setSizePolicy(self, QSizePolicy.Expanding, QSizePolicy.Expanding)
        FigureCanvas.updateGeometry(self)



class MainWindow(QtWidgets.QDialog):
    
    def closeEvent(self, event):
        QtWidgets.QApplication.quit()

    def __init__(self, parent=None):
        super(MainWindow, self).__init__(parent)
        
        uic.loadUi(os.path.join(os.path.dirname(__file__), 'ui', 'DataBrowser.ui'), self)
        self._setup_window()
        self.expPath='C:/'
        self.dataPath=''
        self.filelist=[]
        self.scanlist=[]
        self.bTaipan=True
        self.curData=pd.DataFrame()
        self.curScanInf= {}
        
        self.cs = None
        #self.
        
        self.initialcurve=None
        self.fitcurve=None
        
        self.taipan= Taipan( expnum='1200', title="no decided", sample="Unknown Sample", user=['UnknowA', 'UnknowB'])
        self.sika= Sika( expnum='100', title="no decided", sample="Unknown Sample", user=['UnknowA', 'UnknowB'])

        self.browsePlot = QVBoxLayout(self.browsePlotCanvas)
        self.graphPlot  = QVBoxLayout(self.graphPlotCanvas)
        self.contourPlot = QVBoxLayout(self.contourPlotCanvas)
        
        self.initUI()


    def _setup_window(self):
        # Resizable / maximisable window that always fits the screen it opens on
        # (e.g. 1366x768 laptops), instead of the old fixed 857x891 dialog.
        self.setWindowFlags(self.windowFlags()
                            | Qt.WindowMinimizeButtonHint
                            | Qt.WindowMaximizeButtonHint)
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            width = min(1200, avail.width() - 20)
            height = min(680, avail.height() - 60)
            self.setMinimumSize(min(self.minimumWidth(), width), min(self.minimumHeight(), height))
            self.resize(width, height)
            self.move(avail.x() + (avail.width() - width) // 2,
                      avail.y() + max(0, (avail.height() - height) // 3))
        # Peak checkboxes switch their whole parameter row on/off (like the old group boxes did)
        for chk, row in ((self.groupPeakA, self.peakRowA),
                         (self.groupPeakB, self.peakRowB),
                         (self.groupPeakC, self.peakRowC)):
            chk.toggled.connect(row.setEnabled)
            row.setEnabled(chk.isChecked())
        # Give the plot more room than the text panel in the Browse tab
        self.browseSplitter.setStretchFactor(0, 3)
        self.browseSplitter.setStretchFactor(1, 2)

    def _add_plot(self, layout, canvas):
        # Matplotlib toolbar (zoom / pan / save) above the canvas
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(NavigationToolbar(canvas, self))
        layout.addWidget(canvas)

    def initUI(self):
        self.radioTaipan.setChecked(True)

        self.browseCanvas = TASCanvas(self.browsePlotCanvas, width=451, height=281, dpi=100)
        self._add_plot(self.browsePlot, self.browseCanvas)

        self.graphCanvas = TASCanvas(self.graphPlotCanvas, width=531, height=341, dpi=100)
        self._add_plot(self.graphPlot, self.graphCanvas)
        
        self.contourCanvas = ContourCanvas(self.contourPlotCanvas, width=531, height=531, dpi=100)
        self._add_plot(self.contourPlot, self.contourCanvas)
        
        self.btnExpPath.clicked.connect(self.exp_path_selection)
        self.spinboxScanNum.valueChanged.connect(self.scan_number_changed)
        self.editExpPath.setReadOnly(True)
        self.radioTaipan.clicked.connect(self.instr_changed)
        self.radioSika.clicked.connect(self.instr_changed)
        self.mainTab.currentChanged.connect(self.tabChanged)
        self.spinNoPeaks.valueChanged.connect(self.peakmum_changed)
        self.btnGraphFit.clicked.connect(self.btnGraphFit_clicked)
        self.btnGraphInitial.clicked.connect(self.btnGraphInitial_clicked)
        self.spinBoxGraph.valueChanged.connect(self.graph_number_changed)
        self.btnPlotContour.clicked.connect(self.btnPlotContour_clicked)  
        self.btnGraphPlot.clicked.connect(self.btnGraphPlot_clicked) 
        
        self.btnScanSim.clicked.connect(self.btnScanSim_clicked)
        self.btnSaveScanList.clicked.connect(self.btnSaveScanList_clicked)
        self.btnSaveContour.clicked.connect(self.btnSaveContour_clicked)
        self.btnChooseExtDataFile.clicked.connect(self.choose_ext_data_file)
        self.btnBatchSim.clicked.connect(self.btnBatchSim_clicked)
        
        self.btnSaveContour.clicked.connect(self.btnSaveContour_clicked)
        self.btnSikaScanSim.clicked.connect(self.btnSikaScanSim_clicked)
        self.btnSikaBatchSim.clicked.connect(self.btnSikaBatchSim_clicked)
        
        return
    
    
    def update(self):

        return
    


    def set_experiment_path(self, path):
        selected_path = Path(path).expanduser()
        if selected_path.name.casefold() == "datafiles":
            self.expPath = str(selected_path.parent)
            data_directory = selected_path
        else:
            self.expPath = str(selected_path)
            data_directory = selected_path / "Datafiles"

        self.dataPath = os.path.join(str(data_directory), "")


    def _set_experiment_path_text(self):
        was_blocked = self.editExpPath.blockSignals(True)
        try:
            self.editExpPath.setText(self.expPath)
        finally:
            self.editExpPath.blockSignals(was_blocked)


    def _scan_data_files(self):
        self.filelist = []
        self.scanlist = []
        self.bTaipan = self.radioTaipan.isChecked()
        scan_files = []

        with os.scandir(self.dataPath) as entries:
            for entry in entries:
                if not entry.is_file():
                    continue

                filename = entry.name
                if self.bTaipan and filename.endswith('.dat') and filename.startswith("TAIPAN_exp"):
                    if len(filename) == 29:
                        scan_text = filename[-10:-4]
                    elif len(filename) == 28:
                        scan_text = filename[-9:-4]
                    else:
                        continue
                    if scan_text.isdigit():
                        scan_files.append((int(scan_text), filename))
                elif not self.bTaipan and len(filename) == 15 and filename.find('_') == 4 and filename.endswith('.dat'):
                    scan_text = filename[-10:-4]
                    if scan_text.isdigit():
                        scan_files.append((int(scan_text), filename))

        scan_files.sort(key=lambda item: item[0])
        self.scanlist = [scan_number for scan_number, _ in scan_files]
        self.filelist = [filename for _, filename in scan_files]
        if self.filelist:
            if self.bTaipan:
                self.taipan.expnum = self.filelist[0][10:14]
            else:
                self.sika.expnum = self.filelist[0][0:4]


    def _reset_instrument_state(self):
        self.filelist = []
        self.scanlist = []
        self.bTaipan = self.radioTaipan.isChecked()
        self.curData = pd.DataFrame()
        self.curScanInf = {}
        self.cs = None
        self.initialcurve = None
        self.fitcurve = None
        self.taipanlog = None
        self.sikalog = None

        for canvas in (self.browseCanvas, self.graphCanvas, self.contourCanvas):
            canvas.axes.clear()
            canvas.draw()

        self.logTable.setModel(pandasModel(pd.DataFrame()))
        self.comboXAxis.clear()
        self.editExpNum.clear()
        self.txtDataFile.clear()
        self.txtHKLW.clear()
        self.txtFitParam.clear()
        self.txtFitParamB.clear()

        for spinbox in (self.spinboxScanNum, self.spinBoxGraph):
            signals_blocked = spinbox.blockSignals(True)
            try:
                spinbox.setRange(0, 0)
            finally:
                spinbox.blockSignals(signals_blocked)


    def _restore_instrument_selection(self):
        self.radioTaipan.setChecked(self.bTaipan)
        self.radioSika.setChecked(not self.bTaipan)


    def _create_loading_progress(self):
        progress = QtWidgets.QProgressDialog("Preparing scan data. Please wait...", "", 0, 0, self)
        progress.setWindowTitle("Loading data")
        progress.setWindowModality(Qt.WindowModal)
        progress.setWindowFlag(Qt.WindowCloseButtonHint, False)
        progress.setCancelButton(None)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.show()
        self._loading_progress = progress
        QApplication.processEvents()
        return progress


    def _update_loading_progress(self, progress, instrument, current, total):
        progress.setRange(0, 100)
        progress.setValue(10 + int(80 * current / total))
        progress.setLabelText(f"Scanning {instrument} file headers: {current} of {total}")
        QApplication.processEvents()


    def _finish_loading_progress(self, progress):
        progress.setLabelText("Loading complete.")
        progress.setRange(0, 100)
        progress.setValue(100)
        QApplication.processEvents()
        progress.close()
        self._loading_progress = None


    @_close_loading_progress_on_exit
    def exp_path_selection(self):
        selected_path = QFileDialog.getExistingDirectory(self, "Select Directory", "C:\\")
        if not selected_path:
            self._restore_instrument_selection()
            return

        previous_exp_path = self.expPath
        previous_data_path = self.dataPath
        self.set_experiment_path(selected_path)

        if not os.path.isdir(self.dataPath):
            self.expPath = previous_exp_path
            self.dataPath = previous_data_path
            self._restore_instrument_selection()
            errorbox=QMessageBox()
            errorbox.setText('Could not find the "Datafiles" folder or selected data folder.')
            errorbox.exec_()
        else:
            progress = self._create_loading_progress()
            self._reset_instrument_state()
            self._set_experiment_path_text()
            self._scan_data_files()
            if not self.scanlist:
                progress.close()
                errorbox = QMessageBox()
                errorbox.setText("No Taipan or Sika data files were found in this folder.")
                errorbox.exec_()
                return

            self.spinboxScanNum.setRange(min(self.scanlist), max(self.scanlist))
    
            
            if self.bTaipan:
                expnumpos=self.filelist[0].find('exp')+3
                self.editExpNum.setText(self.filelist[0][expnumpos:expnumpos+4])  #expNNNN
                #print(self.scanlist[0])
                dflist=self.taipan.taipan_scanlist_to_dflist(path=self.dataPath, scanlist=[self.scanlist[0]])
                self.curData=dflist[0].copy()
                self.curScanInf=dflist[0].attrs.copy()
                self.browseCanvas.axes.clear()
                self.browseCanvas.axes.plot(dflist[0][:][self.curScanInf['scanax1']],dflist[0][:]['detector'],'o-')
                self.browseCanvas.axes.grid(axis='both', which='major')
                self.browseCanvas.axes.grid(axis='both', which='minor', linestyle='--')
                self.browseCanvas.axes.set_xlabel(self.curScanInf['scanax1'])
                self.browseCanvas.axes.set_ylabel("Count")
                self.browseCanvas.draw()
                
                progress.setRange(0, 100)
                progress.setValue(10)
                progress.setLabelText("Scanning Taipan file headers. Please wait...")
                QApplication.processEvents()
                self.taipanlog=self.taipan.export_scanlist(
                    path=self.expPath,
                    logfile='LogFile.txt',
                    progress_callback=lambda current, total: self._update_loading_progress(
                        progress, "Taipan", current, total
                    ),
                )
                #print(taipanlog.columns.to_list())
                self.logTable.setModel(pandasModel(self.taipanlog))
                for col in range(self.logTable.horizontalHeader().count()):
                    if col ==0:
                        self.logTable.setColumnWidth(col, 80)
                    if col ==1:
                        self.logTable.setColumnWidth(col, 200)
                    if col ==2:
                        self.logTable.setColumnWidth(col, 400)
                        
                self._set_experiment_path_text()
                self.spinboxScanNum.setValue(self.scanlist[0])
            
                with open(self.dataPath + self.filelist[0], "r") as f:
                    #print("open file:")
                    #print(self.filelist[0])
                    datafiletxt = f.read()
            
                self.txtDataFile.setPlainText(datafiletxt)
                self.txtHKLW.setPlainText(dflist[0].to_string())
                
                ####GraphTab
                self.curData=dflist[0].copy()
                self.curScanInf=dflist[0].attrs.copy()
                self.graphCanvas.axes.clear()
                self.graphCanvas.axes.plot(dflist[0][:][self.curScanInf['scanax1']],dflist[0][:]['detector'],'o-')
                self.graphCanvas.axes.grid(axis='both', which='major')
                self.graphCanvas.axes.grid(axis='both', which='minor', linestyle='--')
                self.graphCanvas.axes.set_xlabel(self.curScanInf['scanax1'])
                self.graphCanvas.axes.set_ylabel("Count")
                self.graphCanvas.draw()
                motorlist=dflist[0].columns.tolist()
                self.comboXAxis.clear()
                self.comboXAxis.addItems(motorlist)
                curIndex=self.comboXAxis.findText(self.curScanInf['scanax1'])
                self.comboXAxis.setCurrentIndex(curIndex)
                self._finish_loading_progress(progress)
                
                ####GraphTab
                
            else:

                self.editExpNum.setText(self.filelist[0][0:4])  #NNNN
                dflist=self.sika.sika_batch_reduction(path=self.dataPath, scanlist=[self.scanlist[0]])
                if dflist is None:
                    del self.scanlist[0]
                    del self.filelist[0]
                    errorbox=QMessageBox()
                    errorbox.setText("There is no data in this data file.")
                    errorbox.exec_()
                    progress.close()
                    
                else:
                    self.curData=dflist[0].copy()
                    self.curScanInf=dflist[0].attrs.copy()  
                    self.browseCanvas.axes.clear()
                    self.browseCanvas.axes.plot(dflist[0][:][self.curScanInf['scanax1']],dflist[0][:]['detector'],'o-')
                    self.browseCanvas.axes.grid(axis='both', which='major')
                    self.browseCanvas.axes.grid(axis='both', which='minor', linestyle='--')
                    self.browseCanvas.axes.set_xlabel(self.curScanInf['scanax1'])
                    self.browseCanvas.axes.set_ylabel("Count")
                    self.browseCanvas.draw()
                    
                    progress.setRange(0, 100)
                    progress.setValue(10)
                    progress.setLabelText("Scanning Sika file headers. Please wait...")
                    QApplication.processEvents()
                    self.sikalog=self.sika.export_scanlist(
                        path=self.dataPath,
                        datafromto=[min(self.scanlist), max(self.scanlist)],
                        progress_callback=lambda current, total: self._update_loading_progress(
                            progress, "Sika", current, total
                        ),
                    )
                    self.logTable.setModel(pandasModel(self.sikalog))
                    for col in range(self.logTable.horizontalHeader().count()):
                        if col ==0:
                            self.logTable.setColumnWidth(col, 100)
                        else:
                            self.logTable.setColumnWidth(col, 250)
                    
                    self._set_experiment_path_text()
                    self.spinboxScanNum.setValue(self.scanlist[0])
                    
                    with open(self.dataPath + self.filelist[0], "r") as f:
                        datafiletxt = f.read()
                
                    self.txtDataFile.setPlainText(datafiletxt)
                    self.txtHKLW.setPlainText(dflist[0].to_string())
                    
                    ##########GraphTab
                    self.curData=dflist[0].copy()
                    self.curScanInf=dflist[0].attrs.copy() 
                    self.graphCanvas.axes.clear()
                    self.graphCanvas.axes.plot(dflist[0][:][self.curScanInf['scanax1']],dflist[0][:]['detector'],'o-')
                    self.graphCanvas.axes.grid(axis='both', which='major')
                    self.graphCanvas.axes.grid(axis='both', which='minor', linestyle='--')
                    self.graphCanvas.axes.set_xlabel(self.curScanInf['scanax1'])
                    self.graphCanvas.axes.set_ylabel("Count")
                    self.graphCanvas.draw()
                    motorlist=dflist[0].columns.tolist()
                    self.comboXAxis.clear()
                    self.comboXAxis.addItems(motorlist)
                    curIndex=self.comboXAxis.findText(self.curScanInf['scanax1'])
                    self.comboXAxis.setCurrentIndex(curIndex)
                    
                    ##########GraphTab

                    self._finish_loading_progress(progress)
                    
    def choose_ext_data_file(self):
        extDataFilePath,_  = QFileDialog.getOpenFileName(self, "Open File", "C:\\Data\\NeutronData\\Taipan", "taipan data files (*.dat)")
        #self.dataPath = self.expPath+'/Datafiles/'

        extDataname = os.path.basename(extDataFilePath)
        extDataPath = os.path.dirname(extDataFilePath)
        
        expnum=extDataname[10:14]  #TAIPAN_exp1295_scan103860
        #print(expnum)
        
        strScanNo = extDataname[extDataname.find('scan')+4:-4]
        #print(strScanNo)
        if strisint(strScanNo):
            extScanNo=int(strScanNo)
            self.extExp=Taipan( expnum=expnum, title="extData", sample="Unknown Sample", user=['UnknowA', 'UnknowB'])
            extdflist=self.extExp.taipan_scanlist_to_dflist(path=extDataPath, scanlist=[extScanNo])
            #self.extData=extdflist[0].copy()
            #self.extScanInf=extinfolist[0].copy()
            #self.browseCanvas.axes.clear()
            #print(extdflist)
            self.browseCanvas.axes.plot(extdflist[0][:][extdflist[0].attrs['scanax1']],extdflist[0][:]['detector'],'r-')
            #self.browseCanvas.axes.grid(axis='both', which='major')
            #self.browseCanvas.axes.grid(axis='both', which='minor', linestyle='--')
            #self.browseCanvas.axes.set_xlabel(extinfolist[0]['scanax'])
            #self.browseCanvas.axes.set_ylabel("Count")
            self.browseCanvas.draw()
    

        return


    def path_changed(self):
        
        self.set_experiment_path(self.editExpPath.text())
        if not os.path.isdir(self.dataPath):
            errorbox=QMessageBox()
            errorbox.setText('Could not find the "Datafiles" folder or selected data folder.')
            errorbox.exec_()
            return
        else:
            progress = self._create_loading_progress()
            self._scan_data_files()
            if not self.scanlist:
                progress.close()
                errorbox = QMessageBox()
                errorbox.setText("No Taipan or Sika data files were found in this folder.")
                errorbox.exec_()
                return
                    
            self.spinboxScanNum.setRange(min(self.scanlist), max(self.scanlist))
            self.spinBoxGraph.setRange(min(self.scanlist), max(self.scanlist))
            
            
            if self.bTaipan:
                expnumpos=self.filelist[0].find('exp')+3
                self.editExpNum.setText(self.filelist[0][expnumpos:expnumpos+4])  #expNNNN
    
                dflist=self.taipan.taipan_scanlist_to_dflist(path=self.dataPath, scanlist=[self.scanlist[0]])
                self.curData=dflist[0].copy()
                self.browseCanvas.axes.clear()
                self.browseCanvas.axes.plot(dflist[0][:][dflist[0].attrs['scanax1']],dflist[0][:]['detector'],'o-')
                self.browseCanvas.axes.grid(axis='both', which='major')
                self.browseCanvas.axes.grid(axis='both', which='minor', linestyle='--')
                self.browseCanvas.axes.set_xlabel(dflist[0].attrs['scanax1'])
                self.browseCanvas.axes.set_ylabel("Count")
                #minY, maxY=self.browseCanvas.axes.get_ylim()
                #self.yMinMax.setText("{:.2f}:{:.2f}".format(minY, maxY))
    
                self.browseCanvas.draw()
                progress.setRange(0, 100)
                progress.setValue(10)
                progress.setLabelText("Scanning Taipan file headers. Please wait...")
                QApplication.processEvents()
                self.taipanlog=self.taipan.export_scanlist(
                    path=self.expPath,
                    logfile='LogFile.txt',
                    progress_callback=lambda current, total: self._update_loading_progress(
                        progress, "Taipan", current, total
                    ),
                )

                #taipanlogB=taipanlog[['scanno', 'scan_num', 'command', 'scantitle']].copy()

                self.logTable.setModel(pandasModel(self.taipanlog))
                #print(self.logTable.horizontalHeader().count())
                for col in range(self.logTable.horizontalHeader().count()):
                    if col ==0:
                        self.logTable.setColumnWidth(col, 100)
                    if col ==1:
                        self.logTable.setColumnWidth(col, 100)
                    if col ==2:
                        self.logTable.setColumnWidth(col, 400)
                
                self._set_experiment_path_text()
                self.spinboxScanNum.setValue(self.scanlist[0])
                
                with open(self.dataPath + self.filelist[0], "r") as f:
                    datafiletxt = f.read()
            
                self.txtDataFile.setPlainText(datafiletxt)
                self.txtHKLW.setPlainText(dflist[0].to_string())
                
                ####GraphTab
                self.curData=dflist[0].copy()
                self.curScanInf=dflist[0].attrs.copy()
                self.graphCanvas.axes.clear()
                self.graphCanvas.axes.plot(dflist[0][:][dflist[0].attrs['scanax1']],dflist[0][:]['detector'],'o-')
                self.graphCanvas.axes.grid(axis='both', which='major')
                self.graphCanvas.axes.grid(axis='both', which='minor', linestyle='--')
                self.graphCanvas.axes.set_xlabel(dflist[0].attrs['scanax1'])
                self.graphCanvas.axes.set_ylabel("Count")
                self.graphCanvas.draw()
                motorlist=dflist[0].columns.tolist()
                self.comboXAxis.clear()
                self.comboXAxis.addItems(motorlist)
                curIndex=self.comboXAxis.findText(dflist[0].attrs['scanax1'])
                self.comboXAxis.setCurrentIndex(curIndex)
                self._finish_loading_progress(progress)
                
                ####GraphTab
    
            else:
    
                
                self.editExpNum.setText(self.filelist[0][0:4])  #NNNN
    
                dflist=self.sika.sika_scanlist_to_dflist(path=self.dataPath, scanlist=[self.scanlist[0]])
                if dflist is None:
                    del self.scanlist[0]
                    del self.filelist[0]
                    errorbox=QMessageBox()
                    errorbox.setText("There is no data in this data file.")
                    errorbox.exec_()
                    progress.close()
                    
                else:
                    self.curData=dflist[0].copy()
                    self.curScanInf=dflist[0].attrs.copy()
                    self.browseCanvas.axes.clear()
                    self.browseCanvas.axes.plot(dflist[0][:][dflist[0].attrs['scanax1']], dflist[0][:]['detector'],'o-')
                    self.browseCanvas.axes.grid(axis='both', which='major')
                    self.browseCanvas.axes.grid(axis='both', which='minor', linestyle='--')
                    self.browseCanvas.axes.set_xlabel(dflist[0].attrs['scanax1'])
                    self.browseCanvas.axes.set_ylabel("Count")
        
                    self.browseCanvas.draw()
                    
                    progress.setRange(0, 100)
                    progress.setValue(10)
                    progress.setLabelText("Scanning Sika file headers. Please wait...")
                    QApplication.processEvents()
                    sikalog=self.sika.export_scanlist(
                        path=self.dataPath,
                        datafromto=[min(self.scanlist), max(self.scanlist)],
                        progress_callback=lambda current, total: self._update_loading_progress(
                            progress, "Sika", current, total
                        ),
                    )
                    self.logTable.setModel(pandasModel(sikalog))
                   
                    for col in range(self.logTable.horizontalHeader().count()):
                        if col ==0:
                            self.logTable.setColumnWidth(col, 80)
                        else:
                            self.logTable.setColumnWidth(col, 250)
                    
                    self._set_experiment_path_text()
                    self.spinboxScanNum.setValue(self.scanlist[0])
                    
                    with open(self.dataPath + self.filelist[0], "r") as f:
                        datafiletxt = f.read()
                
                    self.txtDataFile.setPlainText(datafiletxt)
                    self.txtHKLW.setPlainText(dflist[0].to_string())

                    ##########GraphTab
                    self.curData=dflist[0].copy()
                    self.curScanInf=dflist[0].attrs.copy()
                    self.graphCanvas.axes.clear()
                    self.graphCanvas.axes.plot(dflist[0][:][dflist[0].attrs['scanax1']],dflist[0][:]['detector'],'o-')
                    self.graphCanvas.axes.grid(axis='both', which='major')
                    self.graphCanvas.axes.grid(axis='both', which='minor', linestyle='--')
                    self.graphCanvas.axes.set_xlabel(dflist[0].attrs['scanax1'])
                    self.graphCanvas.axes.set_ylabel("Count")
                    self.graphCanvas.draw()
                    
                    motorlist=dflist[0].columns.tolist()
                    self.comboXAxis.clear()
                    self.comboXAxis.addItems(motorlist)
                    curIndex=self.comboXAxis.findText(dflist[0].attrs['scanax1'])
                    self.comboXAxis.setCurrentIndex(curIndex)
                    
                        ##########GraphTab

                    self._finish_loading_progress(progress)
        

    def instr_changed(self):
        self.exp_path_selection()
            


        

    def scan_number_changed(self):
  
        currentscan = self.spinboxScanNum.value()
        currentfilename=''

        if self.radioTaipan.isChecked():
            
            for filename in self.filelist:
                if  filename[-4:]=='.dat' and filename[0:10]=="TAIPAN_exp":

                    if int(filename[filename.find('scan')+4:-4])==currentscan:   #taipan file name: TAIPAN_exp1305_scan106112.dat
                        currentfilename=filename            
            
            if currentfilename == '':
                errorbox=QMessageBox()
                errorbox.setText("There is no datafile #{} in this folder.".format(currentscan))
                errorbox.exec_()
                return
            else:
                dflist = self.taipan.taipan_scanlist_to_dflist(path=self.dataPath, scanlist=[currentscan])
                self.curData=dflist[0].copy()
                self.curScanInf=dflist[0].copy()
                if not self.checkOverplot.isChecked():
                    self.browseCanvas.axes.clear()
                dataX=dflist[0][:][dflist[0].attrs['scanax1']].to_numpy()
                dataY=dflist[0][:]['detector'].to_numpy()
                self.browseCanvas.axes.plot(dataX,dataY,'o-')
                self.browseCanvas.axes.grid(axis='both', which='major')
                self.browseCanvas.axes.grid(axis='both', which='minor', linestyle='--')
                self.browseCanvas.axes.set_xlabel(dflist[0].attrs['scanax1'])
                self.browseCanvas.axes.set_ylabel("Count")
                
                if self.checkFit.isChecked():
                    if len(dataX) > 4:
                        cur_fitpar, cur_fitdat = fit_peak(dataX, dataY, func='G')
                        self.browseCanvas.axes.plot(cur_fitdat["X"], cur_fitdat["Y_fit"], '-')
    
                        #self.txtFitParam.setPlainText(u"Int: {0:6.2f} \u00B1 {1:6.2f}\nx0: {2:4.4f} \u00B1 {3:4.4f}\nW: {4:4.4f} \u00B1 {5:4.4f}".format(cur_fitpar['A'][0],cur_fitpar['A_err'][0],cur_fitpar['x0'][0],cur_fitpar['x0_err'][0],cur_fitpar['w'][0],cur_fitpar['w_err'][0]))
                        if cur_fitpar['A_err'][0] == None or cur_fitpar['x0_err'][0] == None or cur_fitpar['w_err'][0] == None:
                            self.txtFitParam.setPlainText(u"Fitted Parameters:\nInt: {0} \u00B1 {1}\nx0: {2} \u00B1 {3}\nW: {4} \u00B1 {5}".format(cur_fitpar['A'][0],cur_fitpar['A_err'][0],cur_fitpar['x0'][0],cur_fitpar['x0_err'][0],cur_fitpar['w'][0],cur_fitpar['w_err'][0]))
                        else: 
                            self.txtFitParam.setPlainText(u"Fitted Parameters:\nInt: {0:6.2f} \u00B1 {1:6.2f}\nx0: {2:4.4f} \u00B1 {3:4.4f}\nW: {4:4.4f} \u00B1 {5:4.4f}".format(cur_fitpar['A'][0],cur_fitpar['A_err'][0],cur_fitpar['x0'][0],cur_fitpar['x0_err'][0],cur_fitpar['w'][0],cur_fitpar['w_err'][0]))
                    else:
                        self.txtFitParam.setPlainText("Not enough data to fit.")
                else:
                    self.txtFitParam.setPlainText("")
                if self.chkMinMax.isChecked():

                    minmaxYstr=self.yMinMax.text()
                    minmaxValues=minmaxYstr.split(":")

                    if len(minmaxValues)>1:
                        if strisfloat(minmaxValues[0]) and strisfloat(minmaxValues[1]):
                            self.browseCanvas.axes.set_ylim(float(minmaxValues[0]),float(minmaxValues[1]))

    
                self.browseCanvas.draw()
             
                with open(self.dataPath + currentfilename, "r") as f:
                    datafiletxt = f.read()
                self.txtDataFile.setPlainText(datafiletxt)
                self.txtHKLW.setPlainText(dflist[0].to_string())

        elif self.radioSika.isChecked():
            
            for filename in self.filelist:
               if int(filename[-10:-4])==currentscan:
                   currentfilename=filename
            
            if currentfilename == '':
                errorbox=QMessageBox()
                errorbox.setText("There is no datafile #{} in this folder.".format(currentscan))
                errorbox.exec_()
                return
            else:

                dflist = self.sika.sika_scanlist_to_dflist(path=self.dataPath, scanlist=[currentscan])
                if dflist is None:
                    del self.scanlist[0]
                    del self.filelist[0]
                    errorbox=QMessageBox()
                    errorbox.setText("There is no data in this data file.")
                    errorbox.exec_()
                    
                else:

                    self.curData=dflist[0].copy()
                    self.curScanInf=dflist[0].attrs.copy()
                    if not self.checkOverplot.isChecked():
                        self.browseCanvas.axes.clear()

                    dataX=dflist[0][:][dflist[0].attrs['scanax1']].to_numpy()
                    dataY=dflist[0][:]['detector'].to_numpy()
                    self.browseCanvas.axes.plot(dataX,dataY,'o-')
                    self.browseCanvas.axes.grid(axis='both', which='major')
                    self.browseCanvas.axes.grid(axis='both', which='minor', linestyle='--')
                    self.browseCanvas.axes.set_xlabel(dflist[0].attrs['scanax1'])
                    self.browseCanvas.axes.set_ylabel("Count")
                    if self.checkFit.isChecked():
                        if len(dataX) > 4:
                            cur_fitpar, cur_fitdat = fit_peak(dataX, dataY, func='G')
                            self.browseCanvas.axes.plot(cur_fitdat["X"], cur_fitdat["Y_fit"], '-')
    
                            if cur_fitpar['A_err'][0] is None or cur_fitpar['x0_err'][0] is None or cur_fitpar['w_err'][0] == None:
                                self.txtFitParam.setPlainText(u"Fitted Parameters:\nInt: {} \u00B1 {}\nx0: {} \u00B1 {}\nW: {} \u00B1 {}".format(cur_fitpar['A'][0],cur_fitpar['A_err'][0],cur_fitpar['x0'][0],cur_fitpar['x0_err'][0],cur_fitpar['w'][0],cur_fitpar['w_err'][0]))
                            else: 
                                self.txtFitParam.setPlainText(u"Fitted Parameters:\nInt: {0:6.2f} \u00B1 {1:6.2f}\nx0: {2:4.4f} \u00B1 {3:4.4f}\nW: {4:4.4f} \u00B1 {5:4.4f}".format(cur_fitpar['A'][0],cur_fitpar['A_err'][0],cur_fitpar['x0'][0],cur_fitpar['x0_err'][0],cur_fitpar['w'][0],cur_fitpar['w_err'][0]))
                        else:
                            self.txtFitParam.setPlainText("Not enough data to fit.")
                    else:
                        self.txtFitParam.setPlainText("")
                    if self.chkMinMax.isChecked():

                        minmaxYstr=self.yMinMax.text()
                        minmaxValues=minmaxYstr.split(":")

                        if len(minmaxValues)>1:
                            if strisfloat(minmaxValues[0]) and strisfloat(minmaxValues[1]):
                                self.browseCanvas.axes.set_ylim(float(minmaxValues[0]),float(minmaxValues[1]))

                    self.browseCanvas.draw()

                    with open(self.dataPath + currentfilename, "r") as f:
                        datafiletxt = f.read()
                
                    self.txtDataFile.setPlainText(datafiletxt)
                    self.txtHKLW.setPlainText(dflist[0].to_string())
        
        return



    def graph_number_changed(self):

        self.dataPath=self.expPath+'/Datafiles/'

        if self.radioTaipan.isChecked():
            currentscan = self.spinBoxGraph.value()
            if self.checkGraphComb.isChecked():
                tempscannostr=self.combScanNo.text()
                addlist=list(map(int, tempscannostr.split('+')))
                addlist.append(currentscan)
                print(addlist)
                df_comb = self.taipan.tas_datacombine(path=self.dataPath, scanlist=addlist)

                dflist=[df_comb]

            else:
                dflist = self.taipan.taipan_scanlist_to_dflist(path=self.dataPath, scanlist=[currentscan])
                    
            self.curData=dflist[0].copy()
            self.curScanInf=dflist[0].attrs.copy()
            if not self.checkOverGraph.isChecked():
                self.graphCanvas.axes.clear()
            dataX=dflist[0][:][dflist[0].attrs['scanax1']].to_numpy()
            dataY=dflist[0][:]['detector'].to_numpy()
            self.graphCanvas.axes.plot(dataX,dataY,'o-')
            self.graphCanvas.axes.grid(axis='both', which='major')
            self.graphCanvas.axes.grid(axis='both', which='minor', linestyle='--')
            self.graphCanvas.axes.set_xlabel(dflist[0].attrs['scanax1'])
            self.graphCanvas.axes.set_ylabel("Count")
            
            if self.checkGraphComp.isChecked():
                compScanNoStr=self.compScanNo.text()
                complist=parse_number_string(compScanNoStr)
                compdflist=self.taipan.taipan_scanlist_to_dflist(path=self.dataPath, scanlist=[complist])
                for eachScan in compdflist:
                    compDataX=eachScan[eachScan.attrs['scanax1']].to_numpy()
                    compDataY=eachScan['detector'].to_numpy()
                    self.graphCanvas.axes.plot(compDataX,compDataY,'--')
   
                
            if self.chkMinMaxG.isChecked():

                minmaxYGstr = self.yMinMaxGraph.text()
                minmaxGvalues      = minmaxYGstr.split(":")
                print(minmaxGvalues)
                if len(minmaxGvalues)>1:
                    if strisfloat(minmaxGvalues[0]) and strisfloat(minmaxGvalues[1]):
                        self.graphCanvas.axes.set_ylim(float(minmaxGvalues[0]),float(minmaxGvalues[1]))

            self.graphCanvas.draw()

            curIndex=self.comboXAxis.findText(dflist[0].attrs['scanax1'])
            self.comboXAxis.setCurrentIndex(curIndex)
            

        elif self.radioSika.isChecked():

            currentscan = self.spinBoxGraph.value()

            dflist = self.sika.sika_scanlist_to_dflist(path=self.dataPath, scanlist=[currentscan])
            
            if dflist is None:
                del self.scanlist[0]
                del self.filelist[0]
                errorbox=QMessageBox()
                errorbox.setText("There is no data in this data file.")
                errorbox.exec_()
                return
                
            else:
                self.curData=dflist[0].copy()
                self.curScanInf=dflist[0].attrs.copy()
                if not self.checkOverGraph.isChecked():
                    self.graphCanvas.axes.clear()
                dataX = dflist[0][:][dflist[0].attrs['scanax1']].to_numpy()
                dataY = dflist[0][:]['detector'].to_numpy()
                self.graphCanvas.axes.plot(dataX,dataY,'o-')
                self.graphCanvas.axes.grid(axis='both', which='major')
                self.graphCanvas.axes.grid(axis='both', which='minor', linestyle='--')
                self.graphCanvas.axes.set_xlabel(dflist[0].attrs['scanax1'])
                self.graphCanvas.axes.set_ylabel("Count")
                if self.chkMinMaxG.isChecked():

                    minmaxYGstr = self.yMinMaxGraph.text()
                    minmaxGvalues      = minmaxYGstr.split(":")

                    if len(minmaxGvalues)>1:
                        if strisfloat(minmaxGvalues[0]) and strisfloat(minmaxGvalues[1]):
                            self.graphCanvas.axes.set_ylim(float(minmaxGvalues[0]),float(minmaxGvalues[1]))    
    
                self.graphCanvas.draw()
                print(dflist[0].attrs['scanax1'])
                curIndex=self.comboXAxis.findText(dflist[0].attrs['scanax1'])
                self.comboXAxis.setCurrentIndex(curIndex)
                
                return
        





    def tabChanged(self, index):

        if index == 1:

            if self.spinNoPeaks.value() == 1:
                self.groupPeakA.setChecked(True)
                self.groupPeakB.setChecked(False)
                self.groupPeakC.setChecked(False)
            if self.spinNoPeaks.value() == 2:

                self.groupPeakA.setChecked(True)
                self.groupPeakB.setChecked(True)
                self.groupPeakC.setChecked(False)
            if self.spinNoPeaks.value() == 3:

                self.groupPeakA.setChecked(True)
                self.groupPeakB.setChecked(True)
                self.groupPeakC.setChecked(True)
            
    def btnSaveScanList_clicked(self):
        if self.radioTaipan.isChecked(): 
            path, ok = QFileDialog.getSaveFileName(self, 'Save CSV', os.getenv('HOME'), 'CSV(*.csv)')
            if ok:
                self.taipanlog.to_csv(path)
        elif self.radioSika.isChecked():
            path, ok = QFileDialog.getSaveFileName(self, 'Save CSV', os.getenv('HOME'), 'CSV(*.csv)')
            if ok:
                self.sikalog.to_csv(path)

        return
                        
    def peakmum_changed(self):  
        if self.spinNoPeaks.value() == 1:
            self.groupPeakA.setChecked(True)
            self.groupPeakB.setChecked(False)
            self.groupPeakC.setChecked(False) 
        elif self.spinNoPeaks.value() == 2:
            self.groupPeakA.setChecked(True)
            self.groupPeakB.setChecked(True)
            self.groupPeakC.setChecked(False)
        elif self.spinNoPeaks.value() == 3:
            self.groupPeakA.setChecked(True)
            self.groupPeakB.setChecked(True)
            self.groupPeakC.setChecked(True)     
            
            

    def btnGraphPlot_clicked(self):
        plotXaxis=self.comboXAxis.currentText()
        
        
        if self.radioTaipan.isChecked():
            currentscan = self.spinBoxGraph.value()
            
            dflist = self.taipan.taipan_scanlist_to_dflist(path=self.dataPath, scanlist=[currentscan])
            self.curData=dflist[0].copy()
            self.curScanInf=dflist[0].attrs.copy()
            if not self.checkOverGraph.isChecked():
                self.graphCanvas.axes.clear()
            
            dataX=self.curData[plotXaxis].to_numpy()
            dataY=self.curData['detector'].to_numpy()
            self.graphCanvas.axes.plot(dataX,dataY,'o-')
            self.graphCanvas.axes.grid(axis='both', which='major')
            self.graphCanvas.axes.grid(axis='both', which='minor', linestyle='--')
            self.graphCanvas.axes.set_xlabel(plotXaxis)
            self.graphCanvas.axes.set_ylabel("Count")


            self.graphCanvas.draw()
            
            
        elif self.radioSika.isChecked():

            currentscan = self.spinBoxGraph.value()

            dflist = self.sika.sika_scanlist_to_dflist(path=self.dataPath, scanlist=[currentscan])
            
            if dflist is None:
                del self.scanlist[0]
                del self.filelist[0]
                errorbox=QMessageBox()
                errorbox.setText("There is no data in this data file.")
                errorbox.exec_()
                return
                
            else:
                self.curData=dflist[0].copy()
                self.curScanInf=dflist[0].attrs.copy()
                if not self.checkOverGraph.isChecked():
                    self.graphCanvas.axes.clear()
                dataX=self.curData[plotXaxis].to_numpy()
                dataY=self.curData['detector'].to_numpy()
                self.graphCanvas.axes.plot(dataX,dataY,'o-')
                self.graphCanvas.axes.grid(axis='both', which='major')
                self.graphCanvas.axes.grid(axis='both', which='minor', linestyle='--')
                self.graphCanvas.axes.set_xlabel(plotXaxis)
                self.graphCanvas.axes.set_ylabel("Count")
    
    
                self.graphCanvas.draw()
                
                
        return
                
                    
            
    def btnGraphFit_clicked(self):
        pars = Parameters()

        pars.add('GL_1', value = 1, vary=False)
        pars.add('A_1',  value = self.ampValueA.value(),   vary=not(self.bFixA1.isChecked()))
        pars.add('x0_1', value = self.x0ValueA.value(),    vary=not(self.bFixx01.isChecked()))
        pars.add('w_1',  value = self.widthValueA.value(), vary=not(self.bFixw1.isChecked()))
        
        pars.add('GL_2', value = 1, vary=False)
        pars.add('A_2',  value = self.ampValueB.value(),   vary=not(self.bFixA2.isChecked()))
        pars.add('x0_2', value = self.x0ValueB.value(),    vary=not(self.bFixx02.isChecked()))
        pars.add('w_2',  value = self.widthValueB.value(), vary=not(self.bFixw2.isChecked()))
        
        pars.add('GL_3', value = 1, vary=False)
        pars.add('A_3',  value = self.ampValueC.value(),   vary=not(self.bFixA3.isChecked()))
        pars.add('x0_3', value = self.x0ValueC.value(),    vary=not(self.bFixx02.isChecked()))
        pars.add('w_3',  value = self.widthValueC.value(), vary=not(self.bFixw2.isChecked()))
        
        pars.add('bg',  value = self.bgValue.value(), vary=not(self.bFixbg.isChecked()))
        pars.add('slope',  value = self.slopeValue.value(), vary=not(self.bFixslope.isChecked()))

        
        if self.groupPeakA.isChecked():
            if self.peakShapeA.currentText == 'Gaussian':
                pars['GL_1'].value = 1
            if self.peakShapeA.currentText == 'Lorentzian':
                pars['GL_1'].value = 2
        else:
            print('error')
            pars['GL_1'].value = 0

                

        if self.groupPeakB.isChecked():
            if self.peakShapeB.currentText == 'Gaussian':
                pars['GL_2'].value = 1
            if self.peakShapeB.currentText == 'Lorentzian':
                pars['GL_2'].value = 2
        else:
            pars['GL_2'].value = 0
            pars['A_2'].vary =  False
            pars['x0_2'].vary = False
            pars['w_2'].vary = False
            

        if self.groupPeakC.isChecked():
            if self.peakShapeC.currentText == 'Gaussian':
                pars['GL_3'].value = 1
            if self.peakShapeC.currentText == 'Lorentzian':
                pars['GL_3'].value = 2
        else:
            pars['GL_3'].value = 0
            pars['A_3'].vary =  False
            pars['x0_3'].vary = False
            pars['w_3'].vary = False  

        dataX=self.curData[:][ self.curScanInf['scanax1']].to_numpy()
        if  self.radioTaipan.isChecked():
            dataY=self.curData[:]['detector'].to_numpy()
        elif self.radioSika.isChecked():
            dataY=self.curData[:]['detector'].to_numpy()
        out   = minimize(three_peaks_on_slope_residual, pars, args=(dataX,),   kws={'data': dataY})
        fittedY    =  three_peaks_on_slope_residual(out.params, dataX)
        
        if self.fitcurve ==None:
            self.fitcurve,=self.graphCanvas.axes.plot(dataX,fittedY,'-')
        else:
            self.fitcurve.remove()
            self.fitcurve,=self.graphCanvas.axes.plot(dataX,fittedY,'-')
        self.graphCanvas.draw()
        print(fit_report(out))
        self.ampValueA.setValue(out.params['A_1'])
        self.x0ValueA.setValue(out.params['x0_1'])
        self.widthValueA.setValue(out.params['w_1'])
        
        self.ampValueB.setValue(out.params['A_2'])
        self.x0ValueB.setValue(out.params['x0_2'])
        self.widthValueB.setValue(out.params['w_2'])
        
        
        self.ampValueC.setValue(out.params['A_3'])
        self.x0ValueC.setValue(out.params['x0_3'])
        self.widthValueC.setValue(out.params['w_3'])
        
        self.bgValue.setValue(out.params['bg'])
        self.slopeValue.setValue(out.params['slope'])
        
        outstr="Fitted Parameters:\n"
        for param in out.params:
            print(param)
            print(out.params[param])

        outstr=outstr + "bg: {0:8.4f} \u00B1 {1:8.4f}\n".format(out.params['bg'].value,         out.params['bg'].stderr)
        outstr=outstr + "slope: {0:8.4f} \u00B1 {1:8.4f}\n\n".format(out.params['slope'].value, out.params['slope'].stderr)
        if out.params['GL_1'].value ==1:
            outstr=outstr + "A_1: {0:8.4f} \u00B1 {1:8.4f}\n".format(out.params['A_1'].value,    out.params['A_1'].stderr)
            outstr=outstr + "x0_1: {0:8.4f} \u00B1 {1:8.4f}\n".format(out.params['x0_1'].value,  out.params['x0_1'].stderr)
            outstr=outstr + "w_1: {0:8.4f} \u00B1 {1:8.4f}\n\n".format(out.params['w_1'].value,  out.params['w_1'].stderr)
        if out.params['GL_2'].value ==1:
            outstr=outstr + "A_2: {0:8.4f} \u00B1 {1:8.4f}\n".format(out.params['A_2'].value,    out.params['A_2'].stderr) 
            outstr=outstr + "x0_2: {0:8.4f} \u00B1 {1:8.4f}\n".format(out.params['x0_2'].value,  out.params['x0_2'].stderr) 
            outstr=outstr + "w_2: {0:8.4f} \u00B1 {1:8.4f}\n\n".format(out.params['w_2'].value,  out.params['w_2'].stderr) 
        if out.params['GL_3'].value ==1:
            outstr=outstr + "A_3: {0:8.4f} \u00B1 {1:8.4f}\n".format(out.params['A_3'].value,    out.params['A_3'].stderr)
            outstr=outstr + "x0_3: {0:8.4f} \u00B1 {1:8.4f}\n".format(out.params['x0_3'].value,  out.params['x0_3'].stderr) 
            outstr=outstr + "w_3: {0:8.4f} \u00B1 {1:8.4f}\n\n".format(out.params['w_3'].value,  out.params['w_3'].stderr) 

    
        self.txtFitParamB.setPlainText(outstr)
                  
            
            
    def btnGraphInitial_clicked(self):
        pars = Parameters()

        pars.add('GL_1', value = 1, vary=False)
        pars.add('A_1',  value = self.ampValueA.value(),   vary=not(self.bFixA1.isChecked()))
        pars.add('x0_1', value = self.x0ValueA.value(),    vary=not(self.bFixx01.isChecked()))
        pars.add('w_1',  value = self.widthValueA.value(), vary=not(self.bFixw1.isChecked()))
        
        pars.add('GL_2', value = 1, vary=False)
        pars.add('A_2',  value = self.ampValueB.value(),   vary=not(self.bFixA2.isChecked()))
        pars.add('x0_2', value = self.x0ValueB.value(),    vary=not(self.bFixx02.isChecked()))
        pars.add('w_2',  value = self.widthValueB.value(), vary=not(self.bFixw2.isChecked()))
        
        pars.add('GL_3', value = 1, vary=False)
        pars.add('A_3',  value = self.ampValueC.value(),   vary=not(self.bFixA3.isChecked()))
        pars.add('x0_3', value = self.x0ValueC.value(),    vary=not(self.bFixx02.isChecked()))
        pars.add('w_3',  value = self.widthValueC.value(), vary=not(self.bFixw2.isChecked()))
        
        pars.add('bg',  value = self.bgValue.value(), vary=not(self.bFixbg.isChecked()))
        pars.add('slope',  value = self.slopeValue.value(), vary=not(self.bFixslope.isChecked()))

        
        if self.groupPeakA.isChecked():
            if self.peakShapeA.currentText == 'Gaussian':
                pars['GL_1'].value = 1
            if self.peakShapeA.currentText == 'Lorentzian':
                pars['GL_1'].value = 2
        else:
            print('error')
            pars['GL_1'].value = 0

                

        if self.groupPeakB.isChecked():
            if self.peakShapeB.currentText == 'Gaussian':
                pars['GL_2'].value = 1
            if self.peakShapeB.currentText == 'Lorentzian':
                pars['GL_2'].value = 2
        else:
            pars['GL_2'].value = 0
            pars['A_2'].vary =  False
            pars['x0_2'].vary = False
            pars['w_2'].vary = False
            

        if self.groupPeakC.isChecked():
            if self.peakShapeC.currentText == 'Gaussian':
                pars['GL_3'].value = 1
            if self.peakShapeC.currentText == 'Lorentzian':
                pars['GL_3'].value = 2
        else:
            pars['GL_3'].value = 0
            pars['A_3'].vary   =  False
            pars['x0_3'].vary  = False
            pars['w_3'].vary   = False  

        dataX=self.curData[:][ self.curScanInf['scanax1']].to_numpy()
        initialY=three_peaks_on_slope_residual(pars,dataX)
        if self.initialcurve ==None:
            self.initialcurve,=self.graphCanvas.axes.plot(dataX,initialY,'-')
        else:
            self.initialcurve.remove()
            self.initialcurve,=self.graphCanvas.axes.plot(dataX,initialY,'-')
        self.graphCanvas.draw()
        
        return
        
    def btnScanSim_clicked(self): 
        
        lattice_str= self.txtLatticeParam.text().split()
        vector_str1=self.txtScatterVector1.text().split()
        vector_str2=self.txtScatterVector2.text().split()
        vector_u=np.array([float(vector_str1[0]), float(vector_str1[1]), float(vector_str1[2])])
        vector_v=np.array([float(vector_str2[0]), float(vector_str2[1]), float(vector_str2[2])])
        
        #print(vector_u)
        #print(vector_v)
        ef_sim=float(self.txtFinalEnergy.text())
        drive_cmd= self.txtDriveCmd.text()
        scan_cmd=self.txtCmdToSim.text()
        
        if len(lattice_str) == 6:
            aa = float(lattice_str[0])
            bb =float(lattice_str[1])
            cc =float(lattice_str[2])
            alpha1=float(lattice_str[3])
            beta1=float(lattice_str[4])
            gamma1=float(lattice_str[5])
            
            exp=self.taipan.taipan_expconfig(ef=ef_sim)
            exp.sample.a=aa
            exp.sample.b=bb
            exp.sample.c=cc
            exp.sample.alpha=alpha1
            exp.sample.beta=beta1
            exp.sample.gamma=gamma1
            exp.mono.tau      = self.taipanMono.currentText() # 'PG(002)'
            collim = self.taipanCollimation.text().split()
            if len(collim) == 4:
                if strisint(collim[0]) and  strisint(collim[1]) and strisint(collim[2]) and strisint(collim[3]):
                    exp.hcol = [collim[0], collim[1], collim[2],120]
            
            exp.sample.u       = vector_u  #np.array([1, 0, 0])
            exp.sample.v       = vector_v  #np.array([0, 0, 1])
            
            if scan_cmd[0:5] == 'mscan':
                output=self.taipan.taipan_scansim(cmdline=scan_cmd, exp=exp)
            elif scan_cmd[0:7] == 'runscan':
                output=self.taipan.taipan_scansim(cmdline=drive_cmd+'\n'+scan_cmd, exp=exp)
            self.txtScanSimOutput.setPlainText('')
            #print(output.columns.values)
            self.txtScanSimOutput.setPlainText(output.to_string(float_format=lambda x: "{:.4f}".format(x)))
            #output.to_string()
        else:
            print("error")
            
        return
    
    
    def btnBatchSim_clicked(self): 
        
        batchFile, _  = QFileDialog.getOpenFileName(self, "Open File", "C:\\", "taipan scan batch files (*.txt)")
        
        validation_output,valid_cmd_list=self.taipan.taipan_batch_validate(batchFile)

        
        
        lattice_str= self.txtLatticeParam.text().split()
        vector_str1=self.txtScatterVector1.text().split()
        vector_str2=self.txtScatterVector2.text().split()
        vector_u=np.array([float(vector_str1[0]), float(vector_str1[1]), float(vector_str1[2])])
        vector_v=np.array([float(vector_str2[0]), float(vector_str2[1]), float(vector_str2[2])])
        

        ef_sim=float(self.txtFinalEnergy.text())

        sim_out_str = ""
        temp_index=99
        #output=None
        total_no_point=0
        
        if len(lattice_str) == 6:
            aa = float(lattice_str[0])
            bb =float(lattice_str[1])
            cc =float(lattice_str[2])
            alpha1=float(lattice_str[3])
            beta1=float(lattice_str[4])
            gamma1=float(lattice_str[5])
            
            exp=self.taipan.taipan_expconfig(ef=ef_sim)
            exp.sample.a=aa
            exp.sample.b=bb
            exp.sample.c=cc
            exp.sample.alpha=alpha1
            exp.sample.beta=beta1
            exp.sample.gamma=gamma1
            exp.mono.tau      = self.taipanMono.currentText() # 'PG(002)'
            collim = self.taipanCollimation.text().split()
            if len(collim) == 4:
                if strisint(collim[0]) and  strisint(collim[1]) and strisint(collim[2]) and strisint(collim[3]):
                    exp.hcol = [collim[0], collim[1], collim[2],120]
            
            exp.sample.u       = vector_u  #np.array([1, 0, 0])
            exp.sample.v       = vector_v  #np.array([0, 0, 1])
            
            for index, scan_line in enumerate(valid_cmd_list):
                if scan_line[0:5] == 'drive':
                    temp_index=index
                elif scan_line[0:5] == 'mscan':
                    tempstr=scan_line
                    #print(scan_line)
                    total_no_point= total_no_point + int(tempstr.split()[-3])
                    output=self.taipan.taipan_scansim(cmdline=scan_line, exp=exp)
                    sim_out_str=sim_out_str +"\n\nCommand:\n" + scan_line+ "\n\n" + output.to_string(float_format=lambda x: "{:.4f}".format(x))
            
                elif scan_line[0:7] == 'runscan':
                    tempstr=scan_line
                    #print(scan_line)
                    total_no_point= total_no_point + int(tempstr.split()[-3])
                    output=self.taipan.taipan_scansim(cmdline=valid_cmd_list[temp_index]+'\n'+scan_line, exp=exp)
                    sim_out_str=sim_out_str +"\n\nCommand:\n" + valid_cmd_list[temp_index]+'\n'+scan_line + "\n\n" + output.to_string(float_format=lambda x: "{:.4f}".format(x))
            
            self.txtScanSimOutput.setPlainText('')
            self.txtScanSimOutput.setPlainText(validation_output+"\n\nHere are the simulated scans:\n"+sim_out_str+"\n\nTotal Number of Data Points: {}".format(total_no_point))

        else:
            print("error")
            
        return
    
    def btnSikaScanSim_clicked(self): 
        
        lattice_str= self.txtLatticeOnSika.text().split()
        vector_str1=self.txtSikaVector1.text().split()
        vector_str2=self.txtSikaVector2.text().split()
        vector_u=np.array([float(vector_str1[0]), float(vector_str1[1]), float(vector_str1[2])])
        vector_v=np.array([float(vector_str2[0]), float(vector_str2[1]), float(vector_str2[2])])
        

        ef_sim=float(self.txtSikaEf.text())
        #drive_cmd= self.txtDriveCmd.text()
        scan_cmd=self.txtSikaScanToSim.text()
        
        if len(lattice_str) == 6:
            aa = float(lattice_str[0])
            bb =float(lattice_str[1])
            cc =float(lattice_str[2])
            alpha1=float(lattice_str[3])
            beta1=float(lattice_str[4])
            gamma1=float(lattice_str[5])
            
            exp=self.sika.sika_expconfig(ef=ef_sim)
            exp.sample.a=aa
            exp.sample.b=bb
            exp.sample.c=cc
            exp.sample.alpha=alpha1
            exp.sample.beta=beta1
            exp.sample.gamma=gamma1
            #exp.mono.tau      = self.taipanMono.currentText() # 'PG(002)'
            collim = self.sikaCollimation.text().split()
            if len(collim) == 4:
                if strisint(collim[0]) and  strisint(collim[1]) and strisint(collim[2]) and strisint(collim[3]):
                    exp.hcol = [collim[0], collim[1], collim[2],120]
            
            exp.sample.u       = vector_u  #np.array([1, 0, 0])
            exp.sample.v       = vector_v  #np.array([0, 0, 1])
            
            
            output=self.sika.sika_scansim(command=scan_cmd, exp=exp)
            
            self.txtSikaScanSimOutput.setPlainText('')   #clean the old history
            #print(output.columns.values)
            self.txtSikaScanSimOutput.setPlainText(output.to_string(float_format=lambda x: "{:.4f}".format(x)))
            #output.to_string()
        else:
            print("error")
            
        return
    
    def btnSikaBatchSim_clicked(self): 
        print("button clicked")
        
        batchFile, _  = QFileDialog.getOpenFileName(self, "Open File", "C:\\", "taipan scan batch files (*.txt)")
        
        validation_output,valid_cmd_list=self.sika.sika_batchfile_validate(batchFile)

        
        
        lattice_str = self.txtLatticeOnSika.text().split()
        vector_str1 = self.txtSikaVector1.text().split()
        vector_str2 = self.txtSikaVector2.text().split()
        vector_u = np.array([float(vector_str1[0]), float(vector_str1[1]), float(vector_str1[2])])
        vector_v = np.array([float(vector_str2[0]), float(vector_str2[1]), float(vector_str2[2])])
        
        #print(vector_u)
        #print(vector_v)
        ef_sim = float(self.txtSikaEf.text())
        #drive_cmd= self.txtDriveCmd.text()
        #scan_cmd=self.txtCmdToSim.text()
        sim_out_str = ""
        #temp_index  = 99
        #output=None
        total_no_point = 0
        
        if len(lattice_str) == 6:
            aa = float(lattice_str[0])
            bb =float(lattice_str[1])
            cc =float(lattice_str[2])
            alpha1=float(lattice_str[3])
            beta1=float(lattice_str[4])
            gamma1=float(lattice_str[5])
            
            exp=self.sika.sika_expconfig(ef=ef_sim)
            exp.sample.a=aa
            exp.sample.b=bb
            exp.sample.c=cc
            exp.sample.alpha=alpha1
            exp.sample.beta=beta1
            exp.sample.gamma=gamma1
            
            collim = self.sikaCollimation.text().split()
            if len(collim) == 4:
                if strisint(collim[0]) and  strisint(collim[1]) and strisint(collim[2]) and strisint(collim[3]):
                    exp.hcol = [collim[0], collim[1], collim[2],120]
            
            exp.sample.u       = vector_u  #np.array([1, 0, 0])
            exp.sample.v       = vector_v  #np.array([0, 0, 1])
            
            for index, scan_line in enumerate(valid_cmd_list):

                if scan_line[0:4] == 'scan':

                    print(scan_line)
                    output=self.sika.sika_scansim(command=scan_line, exp=exp)
                    if output is not None:
                        sim_out_str=sim_out_str +"\n\nCommand:\n" + scan_line+ "\n\n" + output.to_string(float_format=lambda x: "{:.4f}".format(x))
            

            
            self.txtSikaScanSimOutput.setPlainText('')
            #print(output.columns.values)
            self.txtSikaScanSimOutput.setPlainText(validation_output+"\n\nHere are the simulated scans:\n"+sim_out_str+"\n\nTotal Number of Data Points: {}".format(total_no_point))
            #output.to_string()
        else:
            print("error")
            
        return
    
    
    def btnSaveContour_clicked(self):
        
        if self.contourCanvas.fig is not None:
            path, ok = QFileDialog.getSaveFileName(self, 'Save Contour Figure', os.getenv('HOME'), 'JPG(*.jpg)')
            if ok:
                self.contourCanvas.fig.savefig(path)
        else:
            print("error")
        
        return


    
    
    def btnPlotContour_clicked(self):
        
        #print(self.combScanNoList.text())
        if self.dataPath == '':
            print('Warning: no data path was choosen.')
            return
        
        scannoString=self.combScanNoList.text()
        
        tempstr="0123456789 +,"
        for eachchar in scannoString:
            if tempstr.find(eachchar)<0:
                errorbox=QMessageBox()
                errorbox.setText("There are some typo in the scan number list! Please check and correct it.")
                errorbox.exec_()
                return
            
        scannoStrList=[substr.strip() for substr in scannoString.split(',')]
        
        scannoList = list([])
        
        for substr in scannoStrList:
            if substr.find('+')>0:
                sublist=list(map(int, substr.split('+')))
                scannoList.append(sublist)
            else:
                scannoList.append(int(substr))
        #print(scannoList)
        
        
        
        motorlist = ['qh', 'qk', 'ql', 'en']
        labellist =  ["QH [rlu]", "QK [rlu]", "QL [rlu]", "E [meV]" ]

        motormapping = dict(zip(motorlist, labellist))
        low           = float(self.contourYmin.text() )
        high          = float(self.contourYmax.text() )
        vminmax       = [int(self.contourImin.text()), int(self.contourImax.text())]
        
        scanaxis1     = self.contourXaxis.text()          #this is the axis change from file to file
        scanaxis1     = scanaxis1.strip()
        scanaxis2     = self.contourYaxis.text()           #this is the scan axis in one data file
        scanaxis2     = scanaxis2.strip()
        plottitle     =  motormapping[scanaxis1] + '-' + motormapping[scanaxis2] + " contour map"

        motorlist = ['qh', 'qk', 'ql', 'en', 'detector', 'monitor']

        dflist=self.taipan.taipan_batch_reduction(self.dataPath, scannoList, motorlist=motorlist)

        all_emin = min(df['en'].min() for df in dflist)
        all_emax = max(df['en'].max() for df in dflist)

        if scanaxis1 in motorlist and scanaxis2 in motorlist:

            if self.radioTaipan.isChecked():
                self.contourCanvas.axes.clear()
                qq,ee,intensity,self.cs=self.taipan.tas_tidy_contour(dflist, vminmax,
                                         x_col=scanaxis1, y_col=scanaxis2, scan_range=[all_emin, all_emax], xlabel=motormapping[scanaxis1],
                                         ylabel=motormapping[scanaxis2], title=plottitle, ax=self.contourCanvas.axes)
    
                self.contourCanvas.draw()

            elif self.radioSika.isChecked():
                self.contourCanvas.axes.clear()
                qq,ee,intensity,self.cs=self.sika.tas_tidy_contour(scanlist=scannoList, vminmax=vminmax,
                                         x_col=scanaxis1, y_col=scanaxis2, scan_range=[all_emin, all_emax], xlabel=motormapping[scanaxis1],
                                         ylabel=motormapping[scanaxis2], title=plottitle, ax=self.contourCanvas.axes)
    
                self.contourCanvas.draw()
            
        else:
            print("Error: Axis names are wrong. Please give correct axis names: qh, qk, ql, en!")
        
        return
                               



def main():     

    # Must be set before QApplication is created
    os.environ["QT_AUTO_SCREEN_SCALE_FACTOR"] = "1"

    # Optional: avoid rounding of scaling factors (Qt ≥ 5.14)
    """
        if hasattr(QtCore.Qt, "HighDpiScaleFactorRoundingPolicy"):
        QtCore.QCoreApplication.setHighDpiScaleFactorRoundingPolicy(
            QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )   
    """

    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__" :
    main()



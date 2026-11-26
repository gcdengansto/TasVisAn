import sys
import time
import os, csv
import logging
import re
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
            return method(self, *args, **kwargs)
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
        if (
            orientation == Qt.Horizontal
            and role == Qt.DisplayRole
            and 0 <= col < len(self._data.columns)
        ):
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
        self.hdfData = pd.DataFrame()
        self.hdfScanTokens = {}
        self.hdfInitialCurve = None
        self.hdfFitCurve = None
        self._hdf_peak_count = 2
        
        self.cs = None
        #self.
        
        self.initialcurve=None
        self.fitcurve=None
        self._peak_count = 0
        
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

    def _clear_graph_axes(self):
        self.graphCanvas.axes.clear()
        self.initialcurve = None
        self.fitcurve = None

    def initUI(self):
        self.radioTaipan.setChecked(True)

        self.browseCanvas = TASCanvas(self.browsePlotCanvas, width=451, height=281, dpi=100)
        self._add_plot(self.browsePlot, self.browseCanvas)

        self.graphCanvas = TASCanvas(self.graphPlotCanvas, width=531, height=341, dpi=100)
        self._add_plot(self.graphPlot, self.graphCanvas)
        
        self.contourCanvas = ContourCanvas(self.contourPlotCanvas, width=531, height=531, dpi=100)
        self._add_plot(self.contourPlot, self.contourCanvas)

        self.hdfCanvas = TASCanvas(self.hdfPlotCanvas, width=531, height=341, dpi=100)
        self._add_plot(QVBoxLayout(self.hdfPlotCanvas), self.hdfCanvas)
        self.hdfDataTable.setModel(pandasModel(self.hdfData))
        self.hdfDataSplitter.setStretchFactor(0, 3)
        self.hdfDataSplitter.setStretchFactor(1, 2)
        self.hdfGraphSplitter.setStretchFactor(0, 3)
        self.hdfGraphSplitter.setStretchFactor(1, 2)
        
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
        self.btnSelectHDFDir.clicked.connect(self.choose_hdf_directory)
        self.spinboxHDFNum.valueChanged.connect(self.hdf_scan_number_changed)
        self.comboHDFXAxis.currentTextChanged.connect(self._hdf_x_axis_changed)
        self.btnHDFPlot.clicked.connect(self.hdf_scan_number_changed)
        self.spinHDFPeakCount.valueChanged.connect(self.hdf_peak_count_changed)
        self.btnHDFInitial.clicked.connect(self.btnHDFInitial_clicked)
        self.btnHDFFit.clicked.connect(self.btnHDFFit_clicked)
        self.hdf_peak_count_changed(self.spinHDFPeakCount.value())
        self._set_hdf_tab_enabled()
        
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
        self.bTaipan = self.radioTaipan.isChecked()
        scan_files = self._find_scan_files(self.dataPath, self.bTaipan)
        self.scanlist = [scan_number for scan_number, _ in scan_files]
        self.filelist = [filename for _, filename in scan_files]
        if self.filelist:
            if self.bTaipan:
                match = re.match(r"^TAIPAN_exp(\d+)_scan", self.filelist[0])
                if match:
                    self.taipan.expnum = match.group(1)
            else:
                self.sika.expnum = self.filelist[0][:4]

    @staticmethod
    def _find_scan_files(directory, is_taipan):
        scan_files = []
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.is_file():
                    continue

                filename = entry.name
                if is_taipan:
                    match = re.fullmatch(r"TAIPAN_exp(\d+)_scan(\d+)\.dat", filename)
                else:
                    match = re.fullmatch(r"(\d{4})_(\d{6})\.dat", filename)
                if match:
                    scan_files.append((int(match.group(2)), filename))

        scan_files.sort(key=lambda item: item[0])
        return scan_files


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
        self._set_hdf_tab_enabled()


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
    def exp_path_selection(self, selected_path=None):
        if selected_path is None:
            dialog_path = self.expPath if os.path.isdir(self.expPath) else "C:\\"
            selected_path = QFileDialog.getExistingDirectory(
                self, "Select Directory", dialog_path
            )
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

            for spinbox in (self.spinboxScanNum, self.spinBoxGraph):
                signals_blocked = spinbox.blockSignals(True)
                try:
                    spinbox.setRange(min(self.scanlist), max(self.scanlist))
                    spinbox.setValue(self.scanlist[0])
                finally:
                    spinbox.blockSignals(signals_blocked)
    
            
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
                self._clear_graph_axes()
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

                self.scan_number_changed()
                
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
                    self._clear_graph_axes()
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
                    self.scan_number_changed()
                    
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
                self._clear_graph_axes()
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
                    self._clear_graph_axes()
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
        self._set_hdf_tab_enabled()
        if self.dataPath and os.path.isdir(self.dataPath):
            try:
                matching_files = self._find_scan_files(
                    self.dataPath, self.radioTaipan.isChecked()
                )
            except OSError:
                matching_files = []
            if matching_files:
                self.exp_path_selection(self.expPath)
                return
        self.exp_path_selection()

    def _set_hdf_tab_enabled(self):
        self.mainTab.setTabEnabled(
            self.mainTab.indexOf(self.hdfTab),
            self.radioTaipan.isChecked(),
        )

    def choose_hdf_directory(self):
        current_path = self.pathTaipanHDF.text() or "C:\\"
        selected_path = QFileDialog.getExistingDirectory(
            self, "Select Taipan HDF Directory", current_path
        )
        if not selected_path:
            return

        self.pathTaipanHDF.setText(selected_path)
        self._scan_hdf_directory()

    def _scan_hdf_directory(self):
        directory = Path(self.pathTaipanHDF.text()).expanduser()
        self.hdfScanTokens = {}
        self.hdfData = pd.DataFrame()
        self.hdfDataTable.setModel(pandasModel(self.hdfData))
        self.comboHDFXAxis.clear()
        self.hdfCanvas.axes.clear()
        self.hdfInitialCurve = None
        self.hdfFitCurve = None
        self.txtHDFFitParam.clear()
        self.hdfCanvas.draw()

        if not directory.is_dir():
            QMessageBox.warning(self, "Taipan HDF", "Select a valid HDF data directory.")
            self._set_hdf_scan_range(0, 0)
            return

        try:
            for entry in directory.iterdir():
                if (
                    not entry.is_file()
                    or not entry.name.startswith("TPN")
                    or not entry.name.endswith(".nx.hdf")
                ):
                    continue
                scan_token = entry.name[3:-7]
                if re.fullmatch(r"0{1,2}\d{6}", scan_token):
                    scan_number = int(scan_token[-6:])
                    previous_token = self.hdfScanTokens.get(scan_number)
                    if previous_token is None or len(scan_token) > len(previous_token):
                        self.hdfScanTokens[scan_number] = scan_token
        except OSError as error:
            QMessageBox.warning(self, "Taipan HDF", "Could not read the HDF directory:\n{}".format(error))
            self._set_hdf_scan_range(0, 0)
            return

        if not self.hdfScanTokens:
            self._set_hdf_scan_range(0, 0)
            QMessageBox.information(
                self,
                "Taipan HDF",
                "No Taipan HDF files matching TPN0nnnnnn.nx.hdf or TPN00nnnnnn.nx.hdf were found.",
            )
            return

        scans = sorted(self.hdfScanTokens)
        self._set_hdf_scan_range(scans[0], scans[-1], scans[0])
        self.hdf_scan_number_changed(scans[0])

    def _set_hdf_scan_range(self, minimum, maximum, value=None):
        signals_blocked = self.spinboxHDFNum.blockSignals(True)
        try:
            self.spinboxHDFNum.setRange(minimum, maximum)
            if value is not None:
                self.spinboxHDFNum.setValue(value)
        finally:
            self.spinboxHDFNum.blockSignals(signals_blocked)

    def hdf_scan_number_changed(self, scan_number=None):
        if scan_number is None or isinstance(scan_number, bool):
            scan_number = self.spinboxHDFNum.value()
        scan_number = int(scan_number)
        scan_token = self.hdfScanTokens.get(scan_number)
        if scan_token is None:
            if self.hdfScanTokens:
                QMessageBox.information(
                    self,
                    "Taipan HDF",
                    "No HDF file was found for scan {}.".format(scan_number),
                )
            else:
                QMessageBox.information(
                    self, "Taipan HDF", "Choose a directory containing Taipan HDF files first."
                )
            return

        try:
            data = self.taipan.taipan_hdf_to_pd(
                path=str(Path(self.pathTaipanHDF.text()).expanduser()),
                scanno=scan_token,
            )
        except (OSError, KeyError, ValueError) as error:
            QMessageBox.warning(
                self,
                "Taipan HDF",
                "Could not load scan {}:\n{}".format(scan_number, error),
            )
            return

        if data is None or data.empty:
            QMessageBox.information(
                self, "Taipan HDF", "Scan {} contains no readable data.".format(scan_number)
            )
            return

        self.hdfData = data
        self.hdfDataTable.setModel(pandasModel(self.hdfData))
        self.hdfCanvas.axes.clear()
        self.hdfInitialCurve = None
        self.hdfFitCurve = None
        self.hdfCanvas.draw()
        self.txtHDFFitParam.clear()
        numeric_columns = [
            column for column in self.hdfData.columns
            if pd.api.types.is_numeric_dtype(self.hdfData[column])
        ]
        self.comboHDFXAxis.clear()
        if not numeric_columns:
            QMessageBox.warning(self, "Taipan HDF", "This scan has no numeric columns to plot.")
            return
        signals_blocked = self.comboHDFXAxis.blockSignals(True)
        try:
            self.comboHDFXAxis.addItems(numeric_columns)
            scan_axis = self.hdfData.attrs.get("scanax1")
            if scan_axis in numeric_columns:
                self.comboHDFXAxis.setCurrentText(scan_axis)
            else:
                preferred_axis = next(
                    (column for column in numeric_columns if column not in ("detector", "monitor")),
                    numeric_columns[0],
                )
                self.comboHDFXAxis.setCurrentText(preferred_axis)
        finally:
            self.comboHDFXAxis.blockSignals(signals_blocked)
        self._hdf_peak_count = self.spinHDFPeakCount.value()
        self._initialize_hdf_peak_parameters(0, self._hdf_peak_count)
        self._plot_hdf_data()

    def _plot_hdf_data(self, *_):
        if self.hdfData.empty:
            return
        self.hdfCanvas.axes.clear()
        self.hdfInitialCurve = None
        self.hdfFitCurve = None
        x_axis = self.comboHDFXAxis.currentText()
        if not x_axis or x_axis not in self.hdfData or "detector" not in self.hdfData:
            self.hdfCanvas.draw()
            return

        data_x = pd.to_numeric(self.hdfData[x_axis], errors="coerce").to_numpy(dtype=float)
        data_y = pd.to_numeric(self.hdfData["detector"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(data_x) & np.isfinite(data_y)
        if not valid.any():
            QMessageBox.warning(self, "Taipan HDF", "The selected axis has no plottable data.")
            self.hdfCanvas.draw()
            return

        self.hdfCanvas.axes.plot(data_x[valid], data_y[valid], "o-")
        self.hdfCanvas.axes.grid(axis="both", which="major")
        self.hdfCanvas.axes.grid(axis="both", which="minor", linestyle="--")
        self.hdfCanvas.axes.set_xlabel(x_axis)
        self.hdfCanvas.axes.set_ylabel("Count")
        self.hdfCanvas.draw()

    def _hdf_x_axis_changed(self, *_):
        self.txtHDFFitParam.clear()
        self._plot_hdf_data()
        if not self.hdfData.empty:
            self._initialize_hdf_peak_parameters(0, self.spinHDFPeakCount.value())

    def _hdf_fit_arrays(self):
        x_axis = self.comboHDFXAxis.currentText()
        if self.hdfData.empty or not x_axis or x_axis not in self.hdfData:
            return None, None
        if "detector" not in self.hdfData:
            QMessageBox.warning(self, "Taipan HDF", "This scan has no detector count column.")
            return None, None

        data_x = pd.to_numeric(self.hdfData[x_axis], errors="coerce").to_numpy(dtype=float)
        data_y = pd.to_numeric(self.hdfData["detector"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(data_x) & np.isfinite(data_y)
        return data_x[valid], data_y[valid]

    def _hdf_peak_controls(self):
        return (
            (self.hdfAmp1, self.hdfCenter1, self.hdfWidth1, self.hdfShape1),
            (self.hdfAmp2, self.hdfCenter2, self.hdfWidth2, self.hdfShape2),
            (self.hdfAmp3, self.hdfCenter3, self.hdfWidth3, self.hdfShape3),
        )

    def _initialize_hdf_peak_parameters(self, previous_count, peak_count):
        data_x, data_y = self._hdf_fit_arrays()
        if data_x is None or not len(data_x):
            return

        maxima = np.flatnonzero(
            (data_y[1:-1] >= data_y[:-2]) & (data_y[1:-1] > data_y[2:])
        ) + 1
        candidates = set(maxima.tolist())
        if len(data_y) == 1 or data_y[0] >= data_y[1]:
            candidates.add(0)
        if len(data_y) > 1 and data_y[-1] >= data_y[-2]:
            candidates.add(len(data_y) - 1)

        min_separation = max(2, len(data_y) // 100)
        selected = []
        for index in sorted(candidates, key=lambda point: data_y[point], reverse=True):
            if all(abs(index - chosen) >= min_separation for chosen in selected):
                selected.append(index)
        for index in np.argsort(data_y)[::-1]:
            index = int(index)
            if all(abs(index - chosen) >= min_separation for chosen in selected):
                selected.append(index)
            if len(selected) >= peak_count:
                break

        steps = np.abs(np.diff(data_x))
        steps = steps[np.isfinite(steps) & (steps > 0)]
        width = 4 * float(np.median(steps)) if len(steps) else None
        for peak_index in range(previous_count, min(peak_count, len(selected))):
            amplitude, center, peak_width, _shape = self._hdf_peak_controls()[peak_index]
            point = selected[peak_index]
            amplitude.setValue(float(data_y[point]))
            center.setValue(float(data_x[point]))
            if width is not None:
                peak_width.setValue(max(width, peak_width.minimum()))

        baseline = float(np.percentile(data_y, 10))
        self.hdfBackground.setValue(baseline)
        self.hdfSlope.setValue(0.0)

    def hdf_peak_count_changed(self, peak_count):
        previous_count = self._hdf_peak_count
        self._hdf_peak_count = peak_count
        for index, (amplitude, center, width, shape) in enumerate(
            self._hdf_peak_controls(), start=1
        ):
            enabled = index <= peak_count
            for control in (amplitude, center, width, shape):
                control.setEnabled(enabled)
        if peak_count > previous_count:
            self._initialize_hdf_peak_parameters(previous_count, peak_count)

    def _hdf_initial_parameters(self):
        peak_count = self.spinHDFPeakCount.value()
        params = Parameters()
        for index, (amplitude, center, width, shape) in enumerate(
            self._hdf_peak_controls(), start=1
        ):
            active = index <= peak_count
            shape_value = 1 if shape.currentText() == "Gaussian" else 2
            params.add("GL_{}".format(index), value=shape_value if active else 0, vary=False)
            params.add(
                "A_{}".format(index),
                value=amplitude.value(),
                vary=active,
            )
            params.add(
                "x0_{}".format(index),
                value=center.value(),
                vary=active,
            )
            params.add(
                "w_{}".format(index),
                value=width.value(),
                min=width.minimum(),
                vary=active,
            )
        params.add("bg", value=self.hdfBackground.value())
        params.add("slope", value=self.hdfSlope.value())
        return params

    def _draw_hdf_model(self, params, data_x, curve_name):
        model = three_peaks_on_slope_residual(params, data_x)
        curve = self.hdfCanvas.axes.plot(data_x, model, "-")[0]
        self.hdfCanvas.draw()
        if curve_name == "initial":
            self.hdfInitialCurve = curve
        else:
            self.hdfFitCurve = curve

    def btnHDFInitial_clicked(self):
        data_x, _data_y = self._hdf_fit_arrays()
        if data_x is None or not len(data_x):
            QMessageBox.warning(self, "Taipan HDF", "Load a scan with plottable data first.")
            return
        self._plot_hdf_data()
        self._draw_hdf_model(self._hdf_initial_parameters(), data_x, "initial")

    def btnHDFFit_clicked(self):
        data_x, data_y = self._hdf_fit_arrays()
        if data_x is None or not len(data_x):
            QMessageBox.warning(self, "Taipan HDF", "Load a scan with plottable data first.")
            return
        peak_count = self.spinHDFPeakCount.value()
        if len(data_x) <= 3 * peak_count + 2:
            QMessageBox.warning(
                self,
                "Taipan HDF",
                "There are not enough data points to fit {} peak(s).".format(peak_count),
            )
            return
        try:
            result = minimize(
                three_peaks_on_slope_residual,
                self._hdf_initial_parameters(),
                args=(data_x,),
                kws={"data": data_y},
            )
        except (ValueError, RuntimeError, TypeError) as error:
            QMessageBox.warning(self, "Taipan HDF", "Peak fitting failed:\n{}".format(error))
            return

        self._plot_hdf_data()
        self._draw_hdf_model(result.params, data_x, "fit")
        for index, (amplitude, center, width, _shape) in enumerate(
            self._hdf_peak_controls(), start=1
        ):
            amplitude.setValue(result.params["A_{}".format(index)].value)
            center.setValue(result.params["x0_{}".format(index)].value)
            width.setValue(result.params["w_{}".format(index)].value)
        self.hdfBackground.setValue(result.params["bg"].value)
        self.hdfSlope.setValue(result.params["slope"].value)

        lines = ["Fit results"]
        for name in ("bg", "slope"):
            parameter = result.params[name]
            uncertainty = (
                "{:.5g}".format(parameter.stderr)
                if parameter.stderr is not None
                else "n/a"
            )
            lines.append("{}: {:.6g} +/- {}".format(name, parameter.value, uncertainty))
        for index in range(1, peak_count + 1):
            for suffix in ("A", "x0", "w"):
                parameter = result.params["{}_{}".format(suffix, index)]
                uncertainty = (
                    "{:.5g}".format(parameter.stderr)
                    if parameter.stderr is not None
                    else "n/a"
                )
                lines.append(
                    "{}_{}: {:.6g} +/- {}".format(
                        suffix, index, parameter.value, uncertainty
                    )
                )
        self.txtHDFFitParam.setPlainText("\n".join(lines))
            


        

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
                self._clear_graph_axes()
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
                    self._clear_graph_axes()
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
            self.peakmum_changed()
            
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
        peak_count = self.spinNoPeaks.value()
        peak_groups = (self.groupPeakA, self.groupPeakB, self.groupPeakC)
        for index, group in enumerate(peak_groups, start=1):
            group.setChecked(index <= peak_count)

        if peak_count > self._peak_count:
            self._initialize_peak_parameters(self._peak_count, peak_count)
        self._peak_count = peak_count

    def _initialize_peak_parameters(self, previous_count, peak_count):
        if self.curData.empty or 'detector' not in self.curData:
            return

        x_axis = self.comboXAxis.currentText() or self.curScanInf.get('scanax1')
        if not x_axis or x_axis not in self.curData:
            return

        data_x = pd.to_numeric(self.curData[x_axis], errors='coerce').to_numpy(dtype=float)
        data_y = pd.to_numeric(self.curData['detector'], errors='coerce').to_numpy(dtype=float)
        valid = np.isfinite(data_x) & np.isfinite(data_y)
        data_x = data_x[valid]
        data_y = data_y[valid]
        if not len(data_x):
            return

        local_maxima = np.flatnonzero(
            (data_y[1:-1] >= data_y[:-2]) & (data_y[1:-1] > data_y[2:])
        ) + 1
        candidates = set(local_maxima.tolist())
        if len(data_y) == 1 or data_y[0] >= data_y[1]:
            candidates.add(0)
        if len(data_y) > 1 and data_y[-1] >= data_y[-2]:
            candidates.add(len(data_y) - 1)

        min_separation = max(2, len(data_y) // 100)
        ranked_indices = sorted(candidates, key=lambda i: data_y[i], reverse=True)
        selected = []
        for index in ranked_indices:
            if all(abs(index - chosen) >= min_separation for chosen in selected):
                selected.append(index)

        if len(selected) < peak_count:
            for index in np.argsort(data_y)[::-1]:
                index = int(index)
                if all(abs(index - chosen) >= min_separation for chosen in selected):
                    selected.append(index)
                    if len(selected) == peak_count:
                        break

        step_sizes = np.abs(np.diff(data_x))
        step_sizes = step_sizes[np.isfinite(step_sizes) & (step_sizes > 0)]
        initial_width = 4 * float(np.median(step_sizes)) if len(step_sizes) else None

        controls = (
            (self.ampValueA, self.x0ValueA, self.widthValueA),
            (self.ampValueB, self.x0ValueB, self.widthValueB),
            (self.ampValueC, self.x0ValueC, self.widthValueC),
        )
        for peak_index in range(previous_count, peak_count):
            if peak_index >= len(selected):
                break
            data_index = selected[peak_index]
            amplitude, center, width = controls[peak_index]
            amplitude.setValue(float(data_y[data_index]))
            center.setValue(float(data_x[data_index]))
            if initial_width is not None:
                width.setValue(initial_width)
            
            

    def btnGraphPlot_clicked(self):
        plotXaxis=self.comboXAxis.currentText()
        
        
        if self.radioTaipan.isChecked():
            currentscan = self.spinBoxGraph.value()
            
            dflist = self.taipan.taipan_scanlist_to_dflist(path=self.dataPath, scanlist=[currentscan])
            self.curData=dflist[0].copy()
            self.curScanInf=dflist[0].attrs.copy()
            if not self.checkOverGraph.isChecked():
                self._clear_graph_axes()
            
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
                    self._clear_graph_axes()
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
        pars.add('x0_3', value = self.x0ValueC.value(),    vary=not(self.bFixx03.isChecked()))
        pars.add('w_3',  value = self.widthValueC.value(), vary=not(self.bFixw3.isChecked()))
        
        pars.add('bg',  value = self.bgValue.value(), vary=not(self.bFixbg.isChecked()))
        pars.add('slope',  value = self.slopeValue.value(), vary=not(self.bFixslope.isChecked()))

        
        if self.groupPeakA.isChecked():
            if self.peakShapeA.currentText() == 'Gaussian':
                pars['GL_1'].value = 1
            if self.peakShapeA.currentText() == 'Lorentzian':
                pars['GL_1'].value = 2
        else:
            print('error')
            pars['GL_1'].value = 0

                

        if self.groupPeakB.isChecked():
            if self.peakShapeB.currentText() == 'Gaussian':
                pars['GL_2'].value = 1
            if self.peakShapeB.currentText() == 'Lorentzian':
                pars['GL_2'].value = 2
        else:
            pars['GL_2'].value = 0
            pars['A_2'].vary =  False
            pars['x0_2'].vary = False
            pars['w_2'].vary = False
            

        if self.groupPeakC.isChecked():
            if self.peakShapeC.currentText() == 'Gaussian':
                pars['GL_3'].value = 1
            if self.peakShapeC.currentText() == 'Lorentzian':
                pars['GL_3'].value = 2
        else:
            pars['GL_3'].value = 0
            pars['A_3'].vary =  False
            pars['x0_3'].vary = False
            pars['w_3'].vary = False  

        dataX=self.curData[:][self.comboXAxis.currentText()].to_numpy()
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
        self.ampValueA.setValue(out.params['A_1'].value)
        self.x0ValueA.setValue(out.params['x0_1'].value)
        self.widthValueA.setValue(out.params['w_1'].value)
        
        self.ampValueB.setValue(out.params['A_2'].value)
        self.x0ValueB.setValue(out.params['x0_2'].value)
        self.widthValueB.setValue(out.params['w_2'].value)
        
        
        self.ampValueC.setValue(out.params['A_3'].value)
        self.x0ValueC.setValue(out.params['x0_3'].value)
        self.widthValueC.setValue(out.params['w_3'].value)
        
        self.bgValue.setValue(out.params['bg'].value)
        self.slopeValue.setValue(out.params['slope'].value)
        
        outstr="Fitted Parameters:\n"
        for param in out.params:
            print(param)
            print(out.params[param])

        def format_parameter(name):
            parameter = out.params[name]
            stderr = "{:8.4f}".format(parameter.stderr) if parameter.stderr is not None else "     n/a"
            return "{0}: {1:8.4f} \u00B1 {2}\n".format(name, parameter.value, stderr)

        outstr += format_parameter('bg')
        outstr += format_parameter('slope') + "\n"
        for peak in range(1, 4):
            if out.params['GL_{}'.format(peak)].value == 1:
                outstr += format_parameter('A_{}'.format(peak))
                outstr += format_parameter('x0_{}'.format(peak))
                outstr += format_parameter('w_{}'.format(peak)) + "\n"

    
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
        pars.add('x0_3', value = self.x0ValueC.value(),    vary=not(self.bFixx03.isChecked()))
        pars.add('w_3',  value = self.widthValueC.value(), vary=not(self.bFixw3.isChecked()))
        
        pars.add('bg',  value = self.bgValue.value(), vary=not(self.bFixbg.isChecked()))
        pars.add('slope',  value = self.slopeValue.value(), vary=not(self.bFixslope.isChecked()))

        
        if self.groupPeakA.isChecked():
            if self.peakShapeA.currentText() == 'Gaussian':
                pars['GL_1'].value = 1
            if self.peakShapeA.currentText() == 'Lorentzian':
                pars['GL_1'].value = 2
        else:
            print('error')
            pars['GL_1'].value = 0

                

        if self.groupPeakB.isChecked():
            if self.peakShapeB.currentText() == 'Gaussian':
                pars['GL_2'].value = 1
            if self.peakShapeB.currentText() == 'Lorentzian':
                pars['GL_2'].value = 2
        else:
            pars['GL_2'].value = 0
            pars['A_2'].vary =  False
            pars['x0_2'].vary = False
            pars['w_2'].vary = False
            

        if self.groupPeakC.isChecked():
            if self.peakShapeC.currentText() == 'Gaussian':
                pars['GL_3'].value = 1
            if self.peakShapeC.currentText() == 'Lorentzian':
                pars['GL_3'].value = 2
        else:
            pars['GL_3'].value = 0
            pars['A_3'].vary   =  False
            pars['x0_3'].vary  = False
            pars['w_3'].vary   = False  

        dataX=self.curData[:][self.comboXAxis.currentText()].to_numpy()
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
